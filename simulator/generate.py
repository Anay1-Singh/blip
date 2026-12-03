"""Generate labeled synthetic events with daily seasonality."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_events(length: int, anomaly_rate: float, seed: int) -> pd.DataFrame:
    """Generate minute-by-minute UTC events and their ground-truth labels.

    The anomaly rate is rounded to the nearest event. Anomalous rows are split
    as evenly as possible among spikes, level shifts, and correlation breaks.
    """
    if length < 1:
        raise ValueError("length must be at least 1")
    if not 0.0 <= anomaly_rate <= 1.0:
        raise ValueError("anomaly_rate must be between 0 and 1")

    rng = np.random.default_rng(seed)
    seasonality = np.sin(2.0 * np.pi * np.arange(length) / 1440)
    feature_a = seasonality + rng.normal(0.0, 0.20, size=length)
    feature_b = feature_a + rng.normal(0.0, 0.10, size=length)
    anomaly_types = np.full(length, "normal", dtype=object)

    anomaly_count = round(length * anomaly_rate)
    spike_count = (anomaly_count + 2) // 3
    shift_count = (anomaly_count + 1) // 3
    break_count = anomaly_count // 3
    shift_width = 30
    injections = (
        [("spike", 1)] * spike_count
        + [("correlation_break", 1)] * break_count
        + [
            ("level_shift", min(shift_width, shift_count - offset))
            for offset in range(0, shift_count, shift_width)
        ]
    )
    rng.shuffle(injections)

    # Reserve one slot per injection, then expand each slot to its full width.
    slot_count = length - anomaly_count + len(injections)
    slots = np.sort(rng.choice(slot_count, size=len(injections), replace=False))
    extra_rows = 0
    for slot, (anomaly_type, width) in zip(slots, injections, strict=True):
        start = slot + extra_rows
        rows = slice(start, start + width)
        if anomaly_type == "spike":
            feature_a[rows] += 5.0
            feature_b[rows] += 5.0
        elif anomaly_type == "level_shift":
            feature_a[rows] += 2.5
            feature_b[rows] += 2.5
        else:
            feature_b[rows] -= 2.0 * feature_a[rows]
        anomaly_types[rows] = anomaly_type
        extra_rows += width - 1

    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2025-01-01", periods=length, freq="min", tz="UTC"
            ),
            "feature_a": feature_a,
            "feature_b": feature_b,
            "is_anomaly": anomaly_types != "normal",
            "anomaly_type": anomaly_types,
        }
    )


def inject_level_drift(events: pd.DataFrame, onset: int, shift: float) -> pd.DataFrame:
    """Shift feature_a from a zero-based onset without changing anomaly labels."""
    if not 0 <= onset < len(events) or not np.isfinite(shift):
        raise ValueError("drift requires a valid onset and finite shift")
    shifted = events.copy()
    shifted.iloc[onset:, shifted.columns.get_loc("feature_a")] += shift
    return shifted


def main() -> None:
    """Run the simulator and write its events to CSV."""
    parser = argparse.ArgumentParser(description="Generate labeled Blip events.")
    parser.add_argument("--length", type=int, default=10_080)
    parser.add_argument("--anomaly-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("events.csv"))
    args = parser.parse_args()

    events = generate_events(args.length, args.anomaly_rate, args.seed)
    events.to_csv(args.output, index=False)
    print(
        f"Wrote {len(events)} events ({events['is_anomaly'].sum()} anomalies) to {args.output}"
    )


if __name__ == "__main__":
    main()
