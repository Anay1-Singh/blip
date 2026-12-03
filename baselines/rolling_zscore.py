"""Score events against a trailing window of prior events."""

import argparse
from pathlib import Path

import pandas as pd

from baselines.metrics import classification_metrics


def rolling_zscore(features: pd.DataFrame, window: int) -> pd.Series:
    """Return the maximum absolute z-score across features for each row.

    Supply numeric features in chronological order. Each feature's mean and
    population standard deviation use the preceding `window` rows. Scores
    are zero until that window is full. A change from a constant history
    scores infinity and an unchanged value scores zero.
    """
    if window < 2:
        raise ValueError("window must be at least 2")

    history = features.shift(1).rolling(window)
    deviations = (features - history.mean()).abs() / history.std(ddof=0)
    return deviations.max(axis=1).fillna(0.0).rename("anomaly_score")


def main() -> None:
    """Score a simulator CSV and print overall and per-type metrics."""
    parser = argparse.ArgumentParser(
        description="Evaluate the rolling z-score baseline."
    )
    parser.add_argument("events", type=Path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=3.0)
    parser.add_argument(
        "--output", type=Path, help="Write the events and their scores to CSV."
    )
    args = parser.parse_args()

    events = pd.read_csv(args.events)
    scores = rolling_zscore(events[["feature_a", "feature_b"]], args.window)
    if args.output is not None:
        events.assign(anomaly_score=scores).to_csv(args.output, index=False)

    is_anomaly = events["is_anomaly"]
    groups = {"overall": pd.Series(True, index=events.index)}
    for anomaly_type in sorted(events.loc[is_anomaly, "anomaly_type"].unique()):
        groups[anomaly_type] = ~is_anomaly | events["anomaly_type"].eq(anomaly_type)

    print(f"{'group':<18} {'positives':>9} {'precision':>10} {'recall':>9} {'f1':>9}")
    for group, mask in groups.items():
        labels = is_anomaly[mask]
        result = classification_metrics(labels, scores[mask], args.threshold)
        print(
            f"{group:<18} {labels.sum():>9} {result['precision']:>10.4f} "
            f"{result['recall']:>9.4f} {result['f1']:>9.4f}"
        )


if __name__ == "__main__":
    main()
