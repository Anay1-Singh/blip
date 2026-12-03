"""Own the lifetime of one existing simulator producer process."""

import os
import subprocess
import sys
from pathlib import Path
from threading import Lock
from uuid import uuid4

from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from api.schemas import StreamStatus
from streaming.keys import CONSUMER_HEARTBEAT_KEY, EVENTS_STREAM, GROUP


class ProducerRunning(Exception):
    """A producer is already running in this service."""


class ProducerControl:
    """Start and stop the shared producer CLI under a single process lock."""

    def __init__(
        self, redis: Redis, redis_url: str, labels_dir: Path, rate: float
    ) -> None:
        self.redis = redis
        self.redis_url = redis_url
        self.labels_dir = labels_dir
        self.rate = rate
        self._lock = Lock()
        self._process: subprocess.Popen | None = None
        self._start_length: int | None = None
        self._stopped_count: int | None = None

    def _running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _status(self) -> StreamStatus:
        running = self._running()
        count = self._stopped_count if self._start_length is None else None
        lag = None
        try:
            with self.redis.pipeline(transaction=True) as snapshot:
                stream_length, heartbeat, groups = (
                    snapshot.xlen(EVENTS_STREAM)
                    .exists(CONSUMER_HEARTBEAT_KEY)
                    .xinfo_groups(EVENTS_STREAM)
                    .execute(raise_on_error=False)
                )
            if isinstance(stream_length, ResponseError):
                raise stream_length
            if heartbeat == 1 and not isinstance(groups, ResponseError):
                group = next(
                    (entry for entry in groups if entry["name"] == GROUP), None
                )
                if group is not None and all(
                    group.get(field) is not None for field in ("lag", "pending")
                ):
                    lag = int(group["lag"]) + int(group["pending"])
            if self._start_length is not None:
                count = max(0, stream_length - self._start_length)
        except (RedisConnectionError, RedisTimeoutError):
            pass
        return StreamStatus(
            state="running" if running else "stopped",
            events_produced=0 if self._process is None else count,
            consumer_lag=lag,
        )

    def status(self) -> StreamStatus:
        """Sample the producer process, stream counters, and consumer liveness."""
        with self._lock:
            return self._status()

    def start(self) -> StreamStatus:
        """Start a new shared producer process, or reject a concurrent start."""
        with self._lock:
            if self._running():
                raise ProducerRunning
            stream_length = self.redis.xlen(EVENTS_STREAM)
            run_id = uuid4().hex
            self.labels_dir.mkdir(parents=True, exist_ok=True)
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "streaming.producer",
                    "--redis-url",
                    self.redis_url,
                    "--run-id",
                    run_id,
                    "--labels",
                    str(self.labels_dir / f"{run_id}.labels.jsonl"),
                    "--rate",
                    str(self.rate),
                ],
                stdout=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self._start_length = stream_length
            self._stopped_count = None
            return self._status()

    def stop(self) -> StreamStatus:
        """Terminate and reap only the producer owned by this service."""
        with self._lock:
            process = self._process
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            status = self._status()
            if status.events_produced is not None:
                self._stopped_count = status.events_produced
                self._start_length = None
            return status
