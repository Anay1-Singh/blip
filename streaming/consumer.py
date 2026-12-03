"""Score an ordered Redis consumer group with a verified frozen checkpoint."""

import argparse
import io
import json
import time
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import torch
from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from models.checkpoint import verified_checkpoint
from models.lagged import (
    _load_model,
    score_spans,
    validation_precision_cutoff,
)
from models.train import Normalizer
from streaming.keys import (
    CONSUMER_HEARTBEAT_KEY,
    DEFAULT_REDIS_URL,
    DRIFT_STREAM,
    EVENTS_STREAM,
    GROUP,
    LAST_FLAG_KEY,
    SCORES_STREAM,
    WORKER,
    run_state_key,
)

if TYPE_CHECKING:
    from drift.detector import Profile

_HEARTBEAT_INTERVAL_SECONDS = 1
_HEARTBEAT_TTL_SECONDS = 5

# An older process can neither refresh nor clear a replacement's marker.
_UPDATE_HEARTBEAT = """
local owner = redis.call('GET', KEYS[1])
if ARGV[2] == '0' then
    if owner == ARGV[1] then
        return redis.call('DEL', KEYS[1])
    end
elseif not owner or owner == ARGV[1] then
    return redis.call('SET', KEYS[1], ARGV[1], 'EX', ARGV[2])
end
return 0
"""

# Acknowledge after the output and rolling state have been written. The state
# comparison prevents a stale process from committing a second output.
_COMMIT = """
if (redis.call('GET', KEYS[3]) or '') ~= ARGV[1] then
    return redis.error_reply('Blip consumer state changed before commit')
end
if ARGV[8] ~= '' then
    local now = redis.call('TIME')
    local scored_us = now[1] .. string.format('%06d', tonumber(now[2]))
    redis.call('XADD', KEYS[2], '*',
        'run_id', ARGV[5], 'sequence', ARGV[6], 'timestamp', ARGV[7],
        'score', ARGV[8], 'alert', ARGV[9], 'produced_us', ARGV[10],
        'scored_us', scored_us)
end
if ARGV[11] ~= '' then
    redis.call('XADD', KEYS[4], '*', 'input_id', ARGV[4], 'run_id', ARGV[5],
        'sequence', ARGV[6], 'timestamp', ARGV[7], 'evidence', ARGV[11])
end
redis.call('SET', KEYS[3], ARGV[2])
if ARGV[12] ~= '' then
    redis.call('SET', KEYS[5], ARGV[12])
end
return redis.call('XACK', KEYS[1], ARGV[3], ARGV[4])
"""


class Consumer:
    """Process one ordered logical worker and recover its pending entries first."""

    def __init__(
        self,
        redis: Redis,
        checkpoint: Path,
        expected_sha256: str,
        *,
        precision_70: bool = False,
        drift_profile: "Profile | None" = None,
    ) -> None:
        self.redis = redis
        self.checkpoint = checkpoint
        self.expected_sha256 = expected_sha256.lower()
        payload = verified_checkpoint(checkpoint, self.expected_sha256)
        saved, self.config, self.model = _load_model(io.BytesIO(payload))
        self.normalizer = Normalizer(**saved["normalizer"])
        self.threshold = saved["threshold"]
        self.operating_point = "precision-70" if precision_70 else "p99"
        if precision_70:
            chosen = validation_precision_cutoff(io.BytesIO(payload))
            if chosen is None:
                raise ValueError(
                    "checkpoint has no qualifying validation precision-70 cutoff"
                )
            self.threshold = chosen
        self._identity = f"{self.expected_sha256}:{self.operating_point}"
        self.drift_profile = drift_profile
        if drift_profile is not None:
            if drift_profile.checkpoint_sha256 != self.expected_sha256:
                raise ValueError("drift profile was locked for a different checkpoint")
            self._identity += f":{drift_profile.identity()}"
        self._states: dict[str, str] = {}
        self._recovering = True
        self._commit = redis.register_script(_COMMIT)
        self.read_seconds = 0.0
        self.inference_seconds = 0.0
        self.commit_seconds = 0.0
        try:
            redis.xgroup_create(EVENTS_STREAM, GROUP, id="0-0", mkstream=True)
        except ResponseError as exc:
            if not str(exc).startswith("BUSYGROUP"):
                raise

    def verify_checkpoint(self) -> None:
        """Verify the checkpoint was preserved after scoring."""
        verified_checkpoint(self.checkpoint, self.expected_sha256)

    def position(self, run_id: str) -> int:
        """Return the most recent committed sequence in this worker's cache."""
        state = self._states.get(run_id)
        return json.loads(state)[0] if state else -1

    def _process(self, message_id: str, event: dict[str, str]) -> None:
        run_id = event["run_id"]
        sequence = int(event["sequence"])
        state_key = run_state_key(run_id)
        if run_id not in self._states:
            self._states[run_id] = self.redis.get(state_key) or ""
        state = self._states[run_id]
        previous, history, identity, *drift_state = (
            json.loads(state) if state else (-1, [], self._identity)
        )
        if identity != self._identity:
            raise ValueError(f"run {run_id} uses a different checkpoint or cutoff")
        if sequence <= previous:
            # Durable state already confirms this sequence was processed.
            self.redis.xack(EVENTS_STREAM, GROUP, message_id)
            return
        if sequence != previous + 1:
            raise ValueError(
                f"run {run_id} expected sequence {previous + 1}, got {sequence}"
            )

        features = [float(event["feature_a"]), float(event["feature_b"])]
        span = history + [features]
        score = ""
        error = None
        alert = 0
        if len(history) == self.config.lag:
            start = time.perf_counter()
            normalized = self.normalizer.transform(np.asarray(span)).reshape(1, -1)
            error = score_spans(self.model, torch.from_numpy(normalized)).item()
            self.inference_seconds += time.perf_counter() - start
            score = repr(error)
            alert = int(error >= self.threshold)

        updated_state = [sequence, span[-self.config.lag :], self._identity]
        evidence = ""
        last_flag = ""
        if self.drift_profile is not None:
            from drift.detector import Detector

            recent, streak = drift_state[0] if drift_state else ([], 0)
            detector = Detector(
                self.drift_profile.settings,
                self.drift_profile.reference,
                recent,
                streak,
            )
            decision = detector.observe(features[0], features[1], error)
            updated_state.append([list(detector.history), detector.streak])
            if decision is not None and decision.flagged:
                last_flag = (
                    datetime.fromisoformat(event["timestamp"])
                    .astimezone(UTC)
                    .isoformat()
                )
            if decision is not None and decision.alarm:
                evidence = json.dumps(asdict(decision))
        updated = json.dumps(updated_state, separators=(",", ":"))
        start = time.perf_counter()
        acknowledged = self._commit(
            keys=[EVENTS_STREAM, SCORES_STREAM, state_key, DRIFT_STREAM, LAST_FLAG_KEY],
            args=[
                state,
                updated,
                GROUP,
                message_id,
                run_id,
                sequence,
                event["timestamp"],
                score,
                alert,
                event["produced_us"],
                evidence,
                last_flag,
            ],
        )
        self.commit_seconds += time.perf_counter() - start
        if acknowledged != 1:
            raise RuntimeError(f"message {message_id} was not pending during commit")
        self._states[run_id] = updated

    def consume_once(self, *, block_ms: int | None = None) -> int:
        """Process pending deliveries before reading a batch of new entries."""
        start = time.perf_counter()
        entries = []
        if self._recovering:
            pending = self.redis.xreadgroup(
                GROUP, WORKER, {EVENTS_STREAM: "0"}, count=64
            )
            entries = pending[0][1] if pending else []
            self._recovering = bool(entries)
        if not entries:
            fresh = self.redis.xreadgroup(
                GROUP, WORKER, {EVENTS_STREAM: ">"}, count=64, block=block_ms
            )
            entries = fresh[0][1] if fresh else []
        self.read_seconds += time.perf_counter() - start
        for message_id, event in entries:
            self._process(message_id, event)
        return len(entries)


def main() -> None:
    """Run the group worker and verify the checkpoint before and after use."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--redis-url", default=DEFAULT_REDIS_URL)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--precision-70", action="store_true")
    parser.add_argument("--drift-profile", type=Path)
    args = parser.parse_args()

    with Redis.from_url(args.redis_url, decode_responses=True) as redis:
        profile = None
        if args.drift_profile is not None:
            from drift.detector import Profile

            profile = Profile.load(args.drift_profile)
        consumer = Consumer(
            redis,
            args.checkpoint,
            args.sha256,
            precision_70=args.precision_70,
            drift_profile=profile,
        )
        owner = uuid4().hex
        heartbeat = redis.register_script(_UPDATE_HEARTBEAT)
        try:
            redis.set(CONSUMER_HEARTBEAT_KEY, owner, ex=_HEARTBEAT_TTL_SECONDS)
            refresh_at = time.monotonic() + _HEARTBEAT_INTERVAL_SECONDS
            print(
                f"Checkpoint SHA-256 verified. {consumer.operating_point} cutoff {consumer.threshold:.9f}.",
                flush=True,
            )
            while True:
                consumer.consume_once(block_ms=1000)
                now = time.monotonic()
                if now >= refresh_at:
                    heartbeat(
                        keys=[CONSUMER_HEARTBEAT_KEY],
                        args=[owner, _HEARTBEAT_TTL_SECONDS],
                    )
                    refresh_at = now + _HEARTBEAT_INTERVAL_SECONDS
        except KeyboardInterrupt:
            pass
        finally:
            with suppress(RedisConnectionError, RedisTimeoutError):
                heartbeat(keys=[CONSUMER_HEARTBEAT_KEY], args=[owner, 0])
            consumer.verify_checkpoint()
            print("Checkpoint SHA-256 verified after scoring.")


if __name__ == "__main__":
    main()
