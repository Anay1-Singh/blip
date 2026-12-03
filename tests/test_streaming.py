import hashlib
import json
import os
import sys
from dataclasses import asdict
from uuid import uuid4

import numpy as np
import pytest
import torch
from redis import Redis

from drift.detector import Profile, Reference, Settings
from drift.experiment import alarms, observations, score_events
from drift.worker import _history
from models.autoencoder import LaggedAutoencoder
from models.lagged import LaggedConfig
from models.train import FEATURES, Normalizer
from simulator.generate import generate_events, inject_level_drift
from streaming.benchmark import verify_equivalence
from streaming.consumer import (
    DRIFT_STREAM,
    GROUP,
    LAST_FLAG_KEY,
    SCORES_STREAM,
    WORKER,
    Consumer,
)
from streaming.producer import EVENTS_STREAM, produce


@pytest.fixture
def checkpoint(tmp_path):
    config = LaggedConfig(lag=6, latent=2)
    torch.manual_seed(42)
    model = LaggedAutoencoder(config.lag, config.hidden, config.latent)
    path = tmp_path / "test-checkpoint.pt"
    torch.save(
        {
            "config": asdict(config),
            "model_state": model.state_dict(),
            "normalizer": asdict(Normalizer([0.0, 0.0], [1.0, 1.0])),
            "threshold": 2.0,
        },
        path,
    )
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def stream():
    url = os.environ.get("BLIP_TEST_REDIS_URL")
    if not url:
        pytest.skip("set BLIP_TEST_REDIS_URL to an isolated Redis test database")
    run_id = uuid4().hex
    with Redis.from_url(url, decode_responses=True) as redis:
        if redis.exists(EVENTS_STREAM, SCORES_STREAM, DRIFT_STREAM, LAST_FLAG_KEY):
            pytest.fail(
                "the Redis test database must be free of Blip streams and drift state"
            )
        try:
            yield redis, run_id
        finally:
            redis.delete(
                EVENTS_STREAM,
                SCORES_STREAM,
                DRIFT_STREAM,
                LAST_FLAG_KEY,
                f"blip:run:{run_id}",
                f"blip:state:{run_id}",
            )


def _results(redis):
    return [entry for _, entry in redis.xrange(SCORES_STREAM)]


def _drain(consumer):
    while consumer.consume_once():
        pass


def test_streaming_matches_batch_and_preserves_order_without_labels(
    stream, checkpoint, tmp_path
):
    redis, run_id = stream
    events = generate_events(length=500, anomaly_rate=0.02, seed=42)
    labels_path = tmp_path / "labels.jsonl"
    produce(redis, events, run_id, labels_path)
    consumer = Consumer(redis, *checkpoint)
    _drain(consumer)

    results = _results(redis)
    assert [int(row["sequence"]) for row in results] == list(range(6, 500))
    assert [row["timestamp"] for row in results] == [
        stamp.isoformat() for stamp in events["timestamp"].iloc[6:]
    ]
    assert all(int(row["scored_us"]) >= int(row["produced_us"]) for row in results)
    _, agreement = verify_equivalence(events, results, consumer)
    assert agreement == 494
    assert all(
        "is_anomaly" not in row and "anomaly_type" not in row
        for _, row in redis.xrange(EVENTS_STREAM)
    )
    labels = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["is_anomaly"] for row in labels] == events["is_anomaly"].tolist()
    consumer.verify_checkpoint()


def test_first_score_is_at_seventh_event(stream, checkpoint, tmp_path):
    redis, run_id = stream
    produce(redis, generate_events(7, 0, 42), run_id, tmp_path / "labels.jsonl")
    consumer = Consumer(redis, *checkpoint)
    _drain(consumer)
    assert [int(row["sequence"]) for row in _results(redis)] == [6]
    assert redis.xpending(EVENTS_STREAM, GROUP)["pending"] == 0


@pytest.mark.parametrize("committed_before_crash", [False, True])
def test_restart_recovers_pending_deliveries_without_duplicate_scores(
    stream, checkpoint, tmp_path, monkeypatch, committed_before_crash
):
    redis, run_id = stream
    events = generate_events(100, 0.02, 42)
    produce(redis, events, run_id, tmp_path / "labels.jsonl")
    consumer = Consumer(redis, *checkpoint)
    assert consumer.consume_once() == 64
    commit = consumer._commit

    def crash(*, keys, args):
        assert int(args[5]) == 64
        assert redis.xpending(EVENTS_STREAM, GROUP)["pending"] == 36
        assert redis.xlen(SCORES_STREAM) == 58
        if committed_before_crash:
            assert commit(keys=keys, args=args) == 1
            assert redis.xlen(SCORES_STREAM) == 59
            assert redis.xpending(EVENTS_STREAM, GROUP)["pending"] == 35
        raise InterruptedError("simulated consumer termination")

    monkeypatch.setattr(consumer, "_commit", crash)
    with pytest.raises(InterruptedError, match="simulated consumer termination"):
        consumer.consume_once()
    assert redis.xpending(EVENTS_STREAM, GROUP)["pending"] == (
        35 if committed_before_crash else 36
    )
    restarted = Consumer(redis, *checkpoint)
    _drain(restarted)
    assert redis.xpending(EVENTS_STREAM, GROUP)["pending"] == 0
    _, agreement = verify_equivalence(events, _results(redis), restarted)
    assert agreement == 94
    restarted.verify_checkpoint()


def test_consumer_rejects_mismatched_checkpoint_before_accessing_redis(checkpoint):
    path, _ = checkpoint
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Consumer(None, path, "0" * 64)


def test_streamed_drift_restart_matches_local_replay_with_platform_specific_ks_ties(
    stream, checkpoint, tmp_path
):
    """Check exact restart replay despite a measured one-event Linux float32 KS tie shift."""
    redis, run_id = stream
    clean = generate_events(120, 0, 42)
    normal = np.tile(np.linspace(-1, 1, 20), 6)
    clean["feature_a"] = clean["feature_b"] = normal
    events = inject_level_drift(clean, onset=70, shift=6.0)
    frozen = Consumer(redis, *checkpoint)
    clean_scores = score_events(clean, frozen.normalizer, frozen.model, frozen.config)
    profile = Profile(
        Settings(20, 0.01, 3),
        Reference(np.column_stack([normal, normal]), np.array(clean_scores[6:])),
        checkpoint[1],
    )
    batch_alarms = list(
        alarms(
            observations(events, frozen.normalizer, frozen.model, frozen.config),
            profile.settings,
            profile.reference,
        )
    )
    windows_alarm = 79
    assert batch_alarms == [windows_alarm]
    labels_path = tmp_path / "adaptation.labels.jsonl"
    produce(redis, events, run_id, labels_path)
    worker = Consumer(redis, *checkpoint, drift_profile=profile)
    assert worker.consume_once() == 64
    restarted = Consumer(redis, *checkpoint, drift_profile=profile)
    _drain(restarted)
    deliveries = [row for _, row in redis.xrange(DRIFT_STREAM)]
    streamed_alarms = [int(row["sequence"]) for row in deliveries]
    scored = _results(redis)
    assert [int(row["sequence"]) for row in scored] == list(range(frozen.config.lag, len(events)))
    scores = [None] * frozen.config.lag + [float(row["score"]) for row in scored]
    replay = zip(events[list(FEATURES)].itertuples(index=False, name=None), scores, strict=True)
    assert streamed_alarms == list(alarms(replay, profile.settings, profile.reference))

    # Single-span float32 scores change the KS ordering of near-ties on Linux.
    assert streamed_alarms == ([78] if sys.platform == "linux" else [windows_alarm])
    assert abs(streamed_alarms[0] - windows_alarm) <= 1
    prefix = _history(redis, deliveries[0], labels_path)
    assert len(prefix) == streamed_alarms[0] + 1
    assert (
        prefix["feature_a"].tolist() == events["feature_a"].iloc[: len(prefix)].tolist()
    )


def _flagging_run(stream, checkpoint, tmp_path, count):
    redis, run_id = stream
    events = generate_events(count, 0, 42)
    events["feature_a"] = 10.0
    events["feature_b"] = 0.0
    profile = Profile(
        Settings(8, 0.01, 3), Reference(np.zeros((64, 2)), np.zeros(64)), checkpoint[1]
    )
    produce(redis, events, run_id, tmp_path / "labels.jsonl")
    return (
        redis,
        events["timestamp"],
        Consumer(redis, *checkpoint, drift_profile=profile),
    )


def test_drift_flag_persists_before_streak_reaches_alarm(stream, checkpoint, tmp_path):
    redis, timestamps, consumer = _flagging_run(stream, checkpoint, tmp_path, count=8)
    _drain(consumer)

    assert redis.get(LAST_FLAG_KEY) == timestamps.iloc[7].isoformat()
    assert not redis.exists(DRIFT_STREAM)


def test_drift_last_flag_advances_on_every_flagged_evaluation(
    stream, checkpoint, tmp_path
):
    redis, timestamps, consumer = _flagging_run(stream, checkpoint, tmp_path, count=11)
    for sequence, timestamp in enumerate(timestamps):
        [(_, [(message_id, event)])] = redis.xreadgroup(
            GROUP, WORKER, {EVENTS_STREAM: ">"}, count=1
        )
        consumer._process(message_id, event)
        assert redis.get(LAST_FLAG_KEY) == (
            timestamp.isoformat() if sequence >= 7 else None
        )

    [(_, alarm)] = redis.xrange(DRIFT_STREAM)
    assert alarm["timestamp"] == timestamps.iloc[9].isoformat()
    assert redis.get(LAST_FLAG_KEY) == timestamps.iloc[10].isoformat()
