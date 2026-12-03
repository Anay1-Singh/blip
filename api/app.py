"""Expose saved results and Redis state without loading any evaluation corpus."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, TypeVar

import numpy as np
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from redis import Redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.control import ProducerControl, ProducerRunning
from api.schemas import (
    BenchmarkResults,
    DriftSettings,
    DriftStatus,
    ErrorResponse,
    EvaluationResults,
    Health,
    Score,
    StreamStatus,
)
from models.checkpoint import verified_checkpoint
from streaming.keys import (
    DEFAULT_REDIS_URL,
    DRIFT_STREAM,
    LAST_FLAG_KEY,
    SCORES_STREAM,
    run_state_key,
)

RUN_15_SHA256 = "6df9bc5c6eff796dc710dfc786276e1ac86697bdd734781d67b89f65f52c8266"
DATA_DIR = Path(__file__).with_name("data")
Limit = Annotated[int, Query(ge=1, le=1000)]
SavedModel = TypeVar("SavedModel", bound=BaseModel)


@dataclass(frozen=True)
class Settings:
    """Frozen inputs and local producer settings for one API process."""

    checkpoint: Path
    drift_profile: Path
    redis_url: str = DEFAULT_REDIS_URL
    evaluation_file: Path = DATA_DIR / "evaluation.json"
    benchmark_file: Path = DATA_DIR / "benchmarks.json"
    labels_dir: Path = Path("blip-labels")
    producer_rate: float = 100
    checkpoint_sha256: str = RUN_15_SHA256


class ApiError(Exception):
    """An API failure with an explicit safe client message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        ErrorResponse(code=code, message=message).model_dump(), status_code=status
    )


def _saved(path: Path, schema: type[SavedModel], name: str) -> SavedModel:
    try:
        return schema.model_validate_json(path.read_bytes())
    except FileNotFoundError as exc:
        raise ApiError(
            404, "saved_results_missing", f"Saved {name} file is missing."
        ) from exc
    except (OSError, ValidationError) as exc:
        raise ApiError(
            500, "invalid_saved_results", f"Saved {name} file cannot be read."
        ) from exc


def _recent(redis: Redis, limit: int, *, alerts_only: bool = False) -> list[Score]:
    selected = []
    cursor = "+"
    while len(selected) < limit:
        entries = redis.xrevrange(SCORES_STREAM, max=cursor, count=limit)
        if not entries:
            break
        selected.extend(
            row for _, row in entries if not alerts_only or row["alert"] == "1"
        )
        cursor = f"({entries[-1][0]}"
    return [Score.model_validate(row) for row in reversed(selected[:limit])]


def _drift_status(redis: Redis, settings: Settings) -> DriftStatus:
    try:
        # Read only the locked settings and checkpoint identifier from the profile.
        with np.load(settings.drift_profile, allow_pickle=False) as profile:
            if str(profile["checkpoint_sha256"]) != settings.checkpoint_sha256.lower():
                raise ValueError("profile checkpoint mismatch")
            locked = DriftSettings.model_validate_json(str(profile["settings"]))
    except FileNotFoundError as exc:
        raise ApiError(
            404, "drift_profile_missing", "The locked drift profile is missing."
        ) from exc
    except (OSError, ValueError, KeyError) as exc:
        raise ApiError(
            500, "invalid_drift_profile", "The locked drift profile cannot be read."
        ) from exc

    with redis.pipeline() as readings:
        alarm_rows, last_flag, scores = (
            readings.xrevrange(DRIFT_STREAM, count=1)
            .get(LAST_FLAG_KEY)
            .xrevrange(SCORES_STREAM, count=1)
            .execute()
        )
    alarm = alarm_rows[0][1] if alarm_rows else {}
    run = scores[0][1]["run_id"] if scores else alarm.get("run_id")
    state = json.loads(redis.get(run_state_key(run)) or "[]") if run else []
    streak = int(state[3][1]) if len(state) > 3 else 0
    return DriftStatus(
        alarm_active=bool(alarm)
        and alarm["run_id"] == run
        and streak >= locked.consecutive,
        alarm_time=alarm.get("timestamp"),
        last_flagged_time=last_flag,
        consecutive_flags=streak,
        settings=locked,
    )


def create_app(settings: Settings) -> FastAPI:
    """Create the local API and verify its frozen checkpoint before serving."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        verified_checkpoint(settings.checkpoint, settings.checkpoint_sha256)
        with Redis.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=0.5,
            socket_timeout=1,
        ) as redis:
            app.state.redis = redis
            app.state.producer = ProducerControl(
                redis, settings.redis_url, settings.labels_dir, settings.producer_rate
            )
            try:
                yield
            finally:
                app.state.producer.stop()

    app = FastAPI(
        title="Blip API",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        responses={
            status: {"model": ErrorResponse} for status in (404, 409, 422, 500, 503)
        },
    )

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError) -> JSONResponse:
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def bad_request(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        issue = exc.errors()[0]
        field = ".".join(str(segment) for segment in issue["loc"])
        return _error(422, "invalid_request", f"{field}: {issue['msg']}")

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error(exc.status_code, "http_error", str(exc.detail))

    @app.exception_handler(RedisConnectionError)
    @app.exception_handler(RedisTimeoutError)
    async def redis_error(request: Request, exc: Exception) -> JSONResponse:
        return _error(503, "redis_unreachable", "Redis is unavailable.")

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        return _error(500, "internal_error", "The request could not be completed.")

    @app.get("/health")
    def health() -> Health:
        try:
            reachable = bool(app.state.redis.ping())
        except (RedisConnectionError, RedisTimeoutError):
            reachable = False
        return Health(
            status="ok" if reachable else "degraded",
            checkpoint_verified=True,
            redis_reachable=reachable,
        )

    @app.get("/scores/recent")
    def scores(limit: Limit = 100) -> list[Score]:
        return _recent(app.state.redis, limit)

    @app.get("/alerts/recent")
    def alerts(limit: Limit = 100) -> list[Score]:
        return _recent(app.state.redis, limit, alerts_only=True)

    @app.get("/drift/status")
    def drift_status() -> DriftStatus:
        return _drift_status(app.state.redis, settings)

    @app.get("/evaluation/results")
    def evaluation() -> EvaluationResults:
        return _saved(settings.evaluation_file, EvaluationResults, "evaluation results")

    @app.get("/benchmarks")
    def benchmarks() -> BenchmarkResults:
        return _saved(settings.benchmark_file, BenchmarkResults, "benchmark results")

    @app.post("/stream/start")
    def start_stream() -> StreamStatus:
        try:
            return app.state.producer.start()
        except ProducerRunning as exc:
            raise ApiError(
                409, "producer_running", "The simulator producer is already running."
            ) from exc

    @app.post("/stream/stop")
    def stop_stream() -> StreamStatus:
        return app.state.producer.stop()

    @app.get("/stream/status")
    def stream_status() -> StreamStatus:
        return app.state.producer.status()

    return app
