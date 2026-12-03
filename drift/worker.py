"""Wait for a Redis drift alarm on an explicitly designated adaptation run."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from redis import Redis

from drift.retrain import RECENT_NORMAL_EVENTS, RetrainingResult, retrain_recent
from models.checkpoint import verified_checkpoint
from streaming.consumer import DRIFT_STREAM
from streaming.producer import DEFAULT_REDIS_URL, EVENTS_STREAM


def _history(redis: Redis, alarm: dict[str, str], labels_path: Path) -> pd.DataFrame:
    end = int(alarm["sequence"])
    labels = {}
    with labels_path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["sequence"] > end:
                break
            labels[row["sequence"]] = row["is_anomaly"]
    records = []
    for _, event in redis.xrange(EVENTS_STREAM, max=alarm["input_id"]):
        if event["run_id"] != alarm["run_id"]:
            continue
        sequence = int(event["sequence"])
        if sequence != len(records) or sequence not in labels:
            raise ValueError("adaptation history or normal labels are incomplete")
        records.append(
            (float(event["feature_a"]), float(event["feature_b"]), labels[sequence])
        )
    if len(records) != end + 1:
        raise ValueError("adaptation data must reach the alarm sequence")
    return pd.DataFrame(records, columns=["feature_a", "feature_b", "is_anomaly"])


def wait_for_retraining(
    redis: Redis,
    run_id: str,
    labels: Path,
    checkpoint: Path,
    sha256: str,
    candidate: Path,
    normal_events: int = RECENT_NORMAL_EVENTS,
) -> tuple[int, RetrainingResult]:
    """Retrain at the first eligible alarm, using only this adaptation run's prefix."""
    verified_checkpoint(checkpoint, sha256)
    offset = "0-0"
    while True:
        deliveries = redis.xread({DRIFT_STREAM: offset}, count=32, block=1000)
        for _, entries in deliveries:
            for offset, alarm in entries:
                if alarm["run_id"] != run_id:
                    continue
                events = _history(redis, alarm, labels)
                if (~events["is_anomaly"]).sum() >= normal_events:
                    result = retrain_recent(
                        events, checkpoint, sha256, candidate, normal_events
                    )
                    return int(alarm["sequence"]), result


def main() -> None:
    """Run a one-candidate retraining worker alongside the Redis consumer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    parser.add_argument("--run-id", required=True, help="Independent adaptation run ID")
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--candidate", required=True, type=Path)
    args = parser.parse_args()
    with Redis.from_url(args.redis_url, decode_responses=True) as redis:
        alarm, result = wait_for_retraining(
            redis,
            args.run_id,
            args.labels,
            args.checkpoint,
            args.sha256,
            args.candidate,
        )
    print(json.dumps({"alarm_sequence": alarm, **asdict(result)}, indent=2))


if __name__ == "__main__":
    main()
