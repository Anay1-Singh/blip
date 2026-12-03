"""Publish ordered simulator events and keep labels in a separate file."""

import argparse
import json
import math
import time
from pathlib import Path
from uuid import uuid4

import pandas as pd
from redis import Redis

from simulator.generate import generate_events
from streaming.keys import DEFAULT_REDIS_URL, EVENTS_STREAM

# Timestamp the input inside Redis so both ends of the latency measurement use
# the same clock, including when producer and consumer run on different hosts.
_PUBLISH = """
local now = redis.call('TIME')
local produced_us = now[1] .. string.format('%06d', tonumber(now[2]))
return redis.call('XADD', KEYS[1], '*',
    'run_id', ARGV[1], 'sequence', ARGV[2], 'timestamp', ARGV[3],
    'feature_a', ARGV[4], 'feature_b', ARGV[5], 'produced_us', produced_us)
"""


def produce(
    redis: Redis,
    events: pd.DataFrame,
    run_id: str,
    labels_path: Path,
    rate: float = 0,
) -> None:
    """Publish a fresh run at the target events/sec, with zero meaning unthrottled."""
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("producer rate must be finite and nonnegative")
    with labels_path.open("x", encoding="utf-8") as labels:
        if not redis.set(f"blip:run:{run_id}", "1", nx=True):
            raise ValueError(f"run ID already used: {run_id}")
        for sequence, row in enumerate(events.itertuples(index=False)):
            record = {
                "sequence": sequence,
                "is_anomaly": bool(row.is_anomaly),
                "anomaly_type": row.anomaly_type,
            }
            labels.write(json.dumps(record) + "\n")

    publish = redis.register_script(_PUBLISH)
    start = time.perf_counter()
    for sequence, row in enumerate(events.itertuples(index=False)):
        if rate:
            delay = start + sequence / rate - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        publish(
            keys=[EVENTS_STREAM],
            args=[
                run_id,
                sequence,
                row.timestamp.isoformat(),
                row.feature_a,
                row.feature_b,
            ],
        )


def main() -> None:
    """Publish the default seed-42 simulator run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    parser.add_argument("--run-id", default=uuid4().hex)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--rate", type=float, default=0)
    args = parser.parse_args()

    events = generate_events(length=10_080, anomaly_rate=0.02, seed=42)
    with Redis.from_url(args.redis_url, decode_responses=True) as redis:
        produce(redis, events, args.run_id, args.labels, args.rate)
    print(
        f"Published {len(events)} events for run {args.run_id}. Labels: {args.labels}"
    )


if __name__ == "__main__":
    main()
