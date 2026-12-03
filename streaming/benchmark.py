"""Measure Redis stream throughput, latency, and batch-score equivalence."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from redis import Redis

from models.lagged import build_spans, endpoint_errors
from simulator.generate import generate_events
from streaming.consumer import SCORES_STREAM, Consumer
from streaming.producer import DEFAULT_REDIS_URL, EVENTS_STREAM, produce

ABSOLUTE_TOLERANCE = 2e-5


def verify_equivalence(
    events: pd.DataFrame, results: list[dict[str, str]], consumer: Consumer
) -> tuple[float, int]:
    """Verify score order, batch equivalence, and exact agreement on alerts."""
    spans = build_spans(events, consumer.normalizer, consumer.config.lag)
    expected_rows = spans.end_rows.tolist()
    streamed_rows = [int(result["sequence"]) for result in results]
    if streamed_rows != expected_rows:
        for index, (expected, actual) in enumerate(zip(expected_rows, streamed_rows)):
            if expected != actual:
                raise AssertionError(
                    f"output {index}: expected sequence {expected}, got {actual}"
                )
        raise AssertionError(
            f"expected {len(expected_rows)} scores, got {len(streamed_rows)}"
        )

    expected = endpoint_errors(consumer.model, spans.values, consumer.config.batch_size)
    expected_alerts = expected.astype(np.float64) >= consumer.threshold
    streamed = np.array([float(result["score"]) for result in results])
    streamed_alerts = np.array([result["alert"] == "1" for result in results])
    differences = np.abs(streamed - expected)
    mismatches = np.flatnonzero(
        ~np.isfinite(differences)
        | (differences > ABSOLUTE_TOLERANCE)
        | (streamed_alerts != expected_alerts)
    )
    if len(mismatches):
        first = mismatches[0]
        raise AssertionError(
            f"sequence {expected_rows[first]}: streaming error {streamed[first]}, "
            f"batch error {expected[first]}, absolute difference {differences[first]}, "
            f"alerts stream={streamed_alerts[first]} batch={expected_alerts[first]}"
        )
    return float(differences.max(initial=0)), len(streamed_alerts)


def _run(
    redis: Redis, consumer: Consumer, events: pd.DataFrame, labels_dir: Path, rate: int
) -> None:
    run_id = uuid4().hex
    with ThreadPoolExecutor(max_workers=1) as pool:
        producer = pool.submit(
            produce, redis, events, run_id, labels_dir / f"{run_id}.labels.jsonl", rate
        )
        while consumer.position(run_id) < len(events) - 1:
            processed = consumer.consume_once(block_ms=1000)
            if producer.done():
                producer.result()
                if not processed:
                    raise AssertionError(
                        f"stream ended before run {run_id} was complete"
                    )
        producer.result()

    inputs = [
        event for _, event in redis.xrange(EVENTS_STREAM) if event["run_id"] == run_id
    ]
    results = [
        event for _, event in redis.xrange(SCORES_STREAM) if event["run_id"] == run_id
    ]
    maximum, alerts = verify_equivalence(events, results, consumer)
    first_input, last_input = (int(inputs[i]["produced_us"]) for i in (0, -1))
    first_score, last_score = (int(results[i]["scored_us"]) for i in (0, -1))
    latencies = (
        np.array([int(row["scored_us"]) - int(row["produced_us"]) for row in results])
        / 1000
    )
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(
        f"{rate or 'unthrottled'}: produced {(len(inputs) - 1) * 1e6 / (last_input - first_input):.1f}/s, "
        f"scored {(len(results) - 1) * 1e6 / (last_score - first_score):.1f}/s, "
        f"latency ms p50={p50:.3f} p95={p95:.3f} p99={p99:.3f}.",
        flush=True,
    )
    print(
        f"  Equivalence atol={ABSOLUTE_TOLERANCE:g}, max difference={maximum:.9g}, "
        f"alert agreement {alerts}/{len(results)}.",
        flush=True,
    )
    print(
        f"  Timed per score: normalize and infer {consumer.inference_seconds / len(results) * 1e6:.1f} us, "
        f"Redis commit {consumer.commit_seconds / len(results) * 1e6:.1f} us. "
        f"Read time including producer wait {consumer.read_seconds:.3f} s.",
        flush=True,
    )


def main() -> None:
    """Run the three load levels against an isolated Redis database."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--precision-70", action="store_true")
    args = parser.parse_args()

    args.labels_dir.mkdir(parents=True, exist_ok=True)
    events = generate_events(length=10_080, anomaly_rate=0.02, seed=42)
    with Redis.from_url(
        args.redis_url, decode_responses=True, socket_timeout=5
    ) as redis:
        print(f"Redis {redis.info('server')['redis_version']}", flush=True)
        for rate in (0, 1000, 100):
            consumer = Consumer(
                redis, args.checkpoint, args.sha256, precision_70=args.precision_70
            )
            try:
                _run(redis, consumer, events, args.labels_dir, rate)
            finally:
                consumer.verify_checkpoint()
        print(
            "Checkpoint SHA-256 verified before and after every load level.", flush=True
        )


if __name__ == "__main__":
    main()
