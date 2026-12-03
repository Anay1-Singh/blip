"""Response schemas for the dashboard-facing API."""

from datetime import UTC
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BaseModel, FiniteFloat

UtcTimestamp = Annotated[
    AwareDatetime, AfterValidator(lambda value: value.astimezone(UTC))
]


class ErrorResponse(BaseModel):
    code: str
    message: str


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    checkpoint_verified: bool
    redis_reachable: bool


class Score(BaseModel):
    sequence: int
    timestamp: UtcTimestamp
    score: FiniteFloat
    alert: bool


class DriftSettings(BaseModel):
    window: int
    alpha: FiniteFloat
    consecutive: int


class DriftStatus(BaseModel):
    alarm_active: bool
    alarm_time: UtcTimestamp | None
    last_flagged_time: UtcTimestamp | None
    consecutive_flags: int
    settings: DriftSettings


class Metrics(BaseModel):
    precision: FiniteFloat | None
    recall: FiniteFloat | None
    f1: FiniteFloat | None
    roc_auc: FiniteFloat | None


class EvaluationGroups(BaseModel):
    overall: Metrics
    spike: Metrics
    correlation_break: Metrics
    level_shift: Metrics


class OperatingPoint(BaseModel):
    threshold: FiniteFloat
    metrics: EvaluationGroups


class EvaluationResults(BaseModel):
    checkpoint: str
    test_events: int
    test_split_scored_once_per_operating_point: bool
    p99: OperatingPoint
    precision_70: OperatingPoint
    z_score: OperatingPoint


class BenchmarkRun(BaseModel):
    target_events_per_second: int | None
    producer_events_per_second: FiniteFloat
    consumer_scores_per_second: FiniteFloat
    latency_p50_ms: FiniteFloat
    latency_p95_ms: FiniteFloat
    latency_p99_ms: FiniteFloat


class BenchmarkResults(BaseModel):
    redis_version: str
    machine: str
    runs: list[BenchmarkRun]


class StreamStatus(BaseModel):
    state: Literal["running", "stopped"]
    events_produced: int | None
    consumer_lag: int | None
