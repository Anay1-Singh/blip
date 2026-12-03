"""Tune on validation, measure held-out drift, and run isolated adaptation."""

import argparse
import io
import itertools
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from drift.detector import Detector, Profile, Reference, Settings, training_reference
from drift.retrain import RECENT_NORMAL_EVENTS, retrain_recent
from models.autoencoder import LaggedAutoencoder
from models.checkpoint import verified_checkpoint
from models.lagged import (
    LaggedConfig,
    _load_model,
    endpoint_errors,
)
from models.train import FEATURES, Normalizer
from models.windows import build_windows, split_events
from simulator.generate import generate_events, inject_level_drift

SCORE_REFERENCE_EVENTS = 480
FALSE_ALARM_TARGET = 0
SHIFT = 2.0
TEST_ONSET = 1500
TEST_SEEDS = (42, 43, 44)
ADAPTATION_SEED = 2026
ADAPTATION_ONSET = 4000
Observation = tuple[tuple[float, float], float | None]


def score_events(
    events: pd.DataFrame,
    normalizer: Normalizer,
    model: LaggedAutoencoder,
    config: LaggedConfig,
) -> list[float | None]:
    """Score an ordered run with the frozen model and restore its warm-up positions."""
    spans = build_windows(
        normalizer.transform(events[list(FEATURES)]),
        np.zeros(len(events), dtype=bool),
        config.lag + 1,
    )
    scores = endpoint_errors(model, spans.values, config.batch_size)
    return [None] * min(config.lag, len(events)) + scores.tolist()


def observations(
    events: pd.DataFrame,
    normalizer: Normalizer,
    model: LaggedAutoencoder,
    config: LaggedConfig,
) -> Iterator[Observation]:
    """Yield ordered features and scores, keeping labels outside the detector."""
    features = events[list(FEATURES)].itertuples(index=False, name=None)
    return zip(features, score_events(events, normalizer, model, config), strict=True)


def alarms(
    observed: Iterable[Observation], settings: Settings, reference: Reference
) -> Iterator[int]:
    """Yield alarm indices by replaying observations through the shared detector."""
    detector = Detector(settings, reference)
    for index, ((feature_a, feature_b), score) in enumerate(observed):
        decision = detector.observe(feature_a, feature_b, score)
        if decision is not None and decision.alarm:
            yield index


def _tune(path, sha256, profile_path, normalizer, model, config):
    events = generate_events(config.length, config.anomaly_rate, config.data_seed)
    _, validation, _ = split_events(events)
    score_ref = score_events(
        validation.iloc[:SCORE_REFERENCE_EVENTS], normalizer, model, config
    )
    reference = Reference(
        training_reference(events), np.array(score_ref[config.lag :], dtype=float)
    )
    tuning = list(
        observations(
            validation.iloc[SCORE_REFERENCE_EVENTS:], normalizer, model, config
        )
    )
    print("| W | Alpha | K | Validation false alarms |", flush=True)
    print("| ---: | ---: | ---: | ---: |", flush=True)
    results = []
    for window, alpha, streak in itertools.product(
        (240, 720, 1440), (0.01, 0.001), (3, 6)
    ):
        settings = Settings(window, alpha, streak)
        count = sum(1 for _ in alarms(tuning, settings, reference))
        print(f"| {window} | {alpha:g} | {streak} | {count} |", flush=True)
        results.append((settings, count))
    choices = [settings for settings, count in results if count <= FALSE_ALARM_TARGET]
    if not choices:
        print(
            f"Stop: target {FALSE_ALARM_TARGET}, best count {min(count for _, count in results)}."
        )
        return
    chosen = min(choices, key=lambda s: (s.window, -s.alpha, s.consecutive))
    Profile(chosen, reference, sha256).save(profile_path)
    print(f"Locked {chosen}. Saved profile {profile_path} for {path.name}.", flush=True)


def _test(profile, normalizer, model, config):
    print(
        f"Using locked profile {profile.settings}. Shift {SHIFT:+g} at index {TEST_ONSET}."
    )
    print(
        "| Seed | First post-onset alarm | Delay (events) | Pre-onset alarms | No-shift false alarms |"
    )
    print("| ---: | ---: | ---: | ---: | ---: |")
    delays = []
    for seed in TEST_SEEDS:
        _, _, held_out = split_events(
            generate_events(config.length, config.anomaly_rate, seed)
        )
        shifted = inject_level_drift(held_out, TEST_ONSET, SHIFT)
        detected = list(
            alarms(
                observations(shifted, normalizer, model, config),
                profile.settings,
                profile.reference,
            )
        )
        false = list(
            alarms(
                observations(held_out, normalizer, model, config),
                profile.settings,
                profile.reference,
            )
        )
        first = next((index for index in detected if index >= TEST_ONSET), None)
        delay = first - TEST_ONSET if first is not None else None
        if delay is not None:
            delays.append(delay)
        print(
            f"| {seed} | {first if first is not None else 'N/A'} | {delay if delay is not None else 'N/A'} | {sum(i < TEST_ONSET for i in detected)} | {len(false)} |",
            flush=True,
        )
    print(
        f"Median delay among {len(delays)}/{len(TEST_SEEDS)} detected runs: {np.median(delays) if delays else 'N/A'} events."
    )


def _adapt(profile, normalizer, model, config, old_path, sha256, candidate):
    events = generate_events(config.length, config.anomaly_rate, ADAPTATION_SEED)
    events = inject_level_drift(events, ADAPTATION_ONSET, SHIFT)
    enough_normal = (~events["is_anomaly"]).cumsum().to_numpy() >= RECENT_NORMAL_EVENTS
    for index in alarms(
        observations(events, normalizer, model, config),
        profile.settings,
        profile.reference,
    ):
        if enough_normal[index]:
            print(
                f"Adaptation seed {ADAPTATION_SEED}: first eligible alarm at {index}, onset {ADAPTATION_ONSET}.",
                flush=True,
            )
            result = retrain_recent(
                events.iloc[: index + 1], old_path, sha256, candidate
            )
            print(json.dumps(asdict(result), indent=2))
            return
    print(
        "No adaptation alarm with enough labeled normal history. No candidate fitted."
    )


def main() -> None:
    """Run one stage of the drift experiment with SHA-256-verified weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("tune", "test", "adapt"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.stage == "adapt" and args.candidate is None:
        parser.error("adapt requires --candidate")
    expected = args.sha256.lower()
    checkpoint, config, model = _load_model(
        io.BytesIO(verified_checkpoint(args.checkpoint, expected))
    )
    normalizer = Normalizer(**checkpoint["normalizer"])
    try:
        if args.stage == "tune":
            _tune(args.checkpoint, expected, args.profile, normalizer, model, config)
        else:
            profile = Profile.load(args.profile)
            if profile.checkpoint_sha256 != expected:
                raise ValueError("drift profile was locked for a different checkpoint")
            if args.stage == "test":
                _test(profile, normalizer, model, config)
            else:
                _adapt(
                    profile,
                    normalizer,
                    model,
                    config,
                    args.checkpoint,
                    expected,
                    args.candidate,
                )
    finally:
        verified_checkpoint(args.checkpoint, expected)
        print("Frozen checkpoint SHA-256 verified after use.")


if __name__ == "__main__":
    main()
