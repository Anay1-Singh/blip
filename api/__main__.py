"""Run the unauthenticated Blip API on loopback with one worker."""

import argparse
import math
from pathlib import Path

import uvicorn

from api.app import DATA_DIR, Settings, create_app
from streaming.keys import DEFAULT_REDIS_URL


def main() -> None:
    """Start the API using the supplied frozen checkpoint and drift profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--drift-profile", type=Path, required=True)
    parser.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--evaluation-file", type=Path, default=DATA_DIR / "evaluation.json"
    )
    parser.add_argument(
        "--benchmark-file", type=Path, default=DATA_DIR / "benchmarks.json"
    )
    parser.add_argument("--labels-dir", type=Path, default=Path("blip-labels"))
    parser.add_argument("--rate", type=float, default=100)
    args = parser.parse_args()
    if not math.isfinite(args.rate) or args.rate < 0:
        parser.error("--rate must be finite and nonnegative")
    settings = Settings(
        checkpoint=args.checkpoint,
        drift_profile=args.drift_profile,
        redis_url=args.redis_url,
        evaluation_file=args.evaluation_file,
        benchmark_file=args.benchmark_file,
        labels_dir=args.labels_dir,
        producer_rate=args.rate,
    )
    uvicorn.run(create_app(settings), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
