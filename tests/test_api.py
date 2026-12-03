import ast
import hashlib
import inspect
import json
import os
import socket
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from redis import Redis

from api import app as service
from api import control, schemas
from api.app import Settings, create_app
from drift.detector import Detector, Profile, Reference
from drift.detector import Settings as DetectorSettings
from models import checkpoint as checkpoint_module
from models import lagged, windows
from models.autoencoder import LaggedAutoencoder
from simulator import generate
from streaming import keys
from streaming.consumer import Consumer
from streaming.keys import (
    CONSUMER_HEARTBEAT_KEY,
    DRIFT_STREAM,
    EVENTS_STREAM,
    GROUP,
    LAST_FLAG_KEY,
    SCORES_STREAM,
    run_state_key,
)
from streaming.producer import produce


@pytest.fixture
def settings(tmp_path):
    checkpoint = tmp_path / "frozen.pt"
    checkpoint.write_bytes(b"known checkpoint bytes")
    sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    profile = tmp_path / "profile.npz"
    np.savez(
        profile,
        checkpoint_sha256=sha256,
        settings='{"window":1440,"alpha":0.01,"consecutive":3}',
    )
    return Settings(
        checkpoint=checkpoint,
        checkpoint_sha256=sha256,
        drift_profile=profile,
        labels_dir=tmp_path / "labels",
        redis_url="redis://127.0.0.1:1/0",
    )


@pytest.fixture
def live_redis(settings):
    url = os.environ.get("BLIP_TEST_REDIS_URL")
    if not url:
        pytest.skip("set BLIP_TEST_REDIS_URL to an isolated Redis test database")
    names = (
        DRIFT_STREAM,
        EVENTS_STREAM,
        SCORES_STREAM,
        LAST_FLAG_KEY,
        CONSUMER_HEARTBEAT_KEY,
        "blip:run:api-test",
        run_state_key("api-test"),
    )
    with Redis.from_url(url, decode_responses=True) as redis:
        if redis.exists(*names):
            pytest.fail("the Redis test database must be free of Blip keys")
        try:
            yield redis, replace(settings, redis_url=url)
        finally:
            redis.delete(*names)


def _write_score(redis, sequence, alert, timestamp="2025-01-07T01:30:00+01:30"):
    redis.xadd(
        SCORES_STREAM,
        {
            "run_id": "api-test",
            "sequence": sequence,
            "timestamp": timestamp,
            "score": 0.5,
            "alert": int(alert),
        },
    )


def test_startup_refuses_checkpoint_with_wrong_hash(settings):
    with (
        pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"),
        TestClient(create_app(replace(settings, checkpoint_sha256="0" * 64))),
    ):
        pytest.fail("startup succeeded with a mismatched checkpoint")


def test_recent_scores_are_limited_ordered_and_in_utc(live_redis):
    redis, settings = live_redis
    for sequence in range(6, 16):
        _write_score(redis, sequence, False)
    with TestClient(create_app(settings)) as client:
        response = client.get("/scores/recent?limit=3")
        assert response.status_code == 200
        scores = response.json()
        assert [score["sequence"] for score in scores] == [13, 14, 15]
        assert scores[0] == {
            "sequence": 13,
            "timestamp": "2025-01-07T00:00:00Z",
            "score": 0.5,
            "alert": False,
        }


def test_recent_alerts_scan_back_for_most_recent_flagged_rows(live_redis):
    redis, settings = live_redis
    for sequence in range(6, 26):
        _write_score(redis, sequence, sequence in (6, 9, 11))
    with TestClient(create_app(settings)) as client:
        response = client.get("/alerts/recent?limit=2")
        assert response.status_code == 200
        alerts = response.json()
        assert [row["sequence"] for row in alerts] == [9, 11]
        assert all(row["alert"] is True for row in alerts)


@pytest.mark.parametrize("endpoint", ["/scores/recent", "/alerts/recent"])
@pytest.mark.parametrize("limit", [0, 1001])
def test_limits_outside_bounds_return_json_422(settings, endpoint, limit):
    with TestClient(create_app(settings)) as client:
        response = client.get(endpoint, params={"limit": limit})
        assert response.status_code == 422
        assert set(response.json()) == {"code", "message"}
        assert response.json()["code"] == "invalid_request"


@pytest.mark.parametrize(
    ("endpoint", "setting", "message"),
    [
        (
            "/evaluation/results",
            "evaluation_file",
            "Saved evaluation results file is missing.",
        ),
        ("/benchmarks", "benchmark_file", "Saved benchmark results file is missing."),
    ],
)
def test_missing_saved_result_is_json_404(
    settings, tmp_path, endpoint, setting, message
):
    missing = replace(settings, **{setting: tmp_path / "absent.json"})
    with TestClient(create_app(missing)) as client:
        response = client.get(endpoint)
        assert response.status_code == 404
        assert response.json() == {"code": "saved_results_missing", "message": message}


def test_health_reports_redis_down_without_disabling_saved_results(settings):
    # Bind without listening to reserve a port with no Redis server on it.
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        down = replace(
            settings, redis_url=f"redis://127.0.0.1:{port.getsockname()[1]}/0"
        )
        with TestClient(create_app(down)) as client:
            assert client.get("/health").json() == {
                "status": "degraded",
                "checkpoint_verified": True,
                "redis_reachable": False,
            }
            assert client.get("/scores/recent").status_code == 503
            results = client.get("/evaluation/results")
            assert results.status_code == 200
            assert results.json()["test_split_scored_once_per_operating_point"] is True
            assert results.json()["precision_70"]["metrics"]["overall"]["f1"] == 0.6
            assert (
                client.get("/benchmarks").json()["runs"][1]["latency_p95_ms"] == 6.169
            )


def test_drift_alarm_time_and_last_flag_are_separate(live_redis):
    redis, settings = live_redis
    _write_score(redis, 1510, True)
    redis.xadd(
        DRIFT_STREAM, {"run_id": "api-test", "timestamp": "2025-01-07T00:00:00+00:00"}
    )
    redis.set(LAST_FLAG_KEY, "2025-01-07T00:03:00+00:00")
    redis.set(run_state_key("api-test"), json.dumps([1510, [], "profile", [[], 6]]))
    with TestClient(create_app(settings)) as client:
        assert client.get("/drift/status").json() == {
            "alarm_active": True,
            "alarm_time": "2025-01-07T00:00:00Z",
            "last_flagged_time": "2025-01-07T00:03:00Z",
            "consecutive_flags": 6,
            "settings": {"window": 1440, "alpha": 0.01, "consecutive": 3},
        }
        redis.set(run_state_key("api-test"), json.dumps([1511, [], "profile", [[], 0]]))
        current = client.get("/drift/status").json()
        assert current["alarm_active"] is False
        assert current["last_flagged_time"] == "2025-01-07T00:03:00Z"


def test_drift_status_reads_real_alarm_and_continues_counting_after_k(
    live_redis, tmp_path
):
    redis, settings = live_redis
    config = lagged.LaggedConfig(lag=6, hidden=8, latent=2)
    model = LaggedAutoencoder(config.lag, config.hidden, config.latent)
    torch.save(
        {
            "config": vars(config),
            "model_state": model.state_dict(),
            "normalizer": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
            "threshold": 1.0,
        },
        settings.checkpoint,
    )
    sha256 = hashlib.sha256(settings.checkpoint.read_bytes()).hexdigest()
    settings.drift_profile.unlink()
    profile = Profile(
        DetectorSettings(8, 0.01, 3), Reference(np.zeros((64, 2)), np.zeros(64)), sha256
    )
    profile.save(settings.drift_profile)
    events = generate.generate_events(13, 0, 42)
    events["feature_a"] = 10.0
    events["feature_b"] = 0.0
    produce(redis, events, "api-test", tmp_path / "drift.labels.jsonl")
    consumer = Consumer(redis, settings.checkpoint, sha256, drift_profile=profile)

    with TestClient(create_app(replace(settings, checkpoint_sha256=sha256))) as client:
        for sequence in range(13):
            [(_, [(message_id, event)])] = redis.xreadgroup(
                GROUP, keys.WORKER, {EVENTS_STREAM: ">"}, count=1
            )
            consumer._process(message_id, event)
            if sequence in (9, 12):
                current = client.get("/drift/status").json()
                assert current["alarm_active"] is True
                assert current["consecutive_flags"] == sequence - 6
                assert current["alarm_time"] == "2025-01-01T00:09:00Z"
                assert (
                    current["last_flagged_time"] == f"2025-01-01T00:{sequence:02d}:00Z"
                )
    assert redis.xlen(DRIFT_STREAM) == 1


def test_second_start_returns_conflict_and_stop_reaps_owned_producer(
    live_redis, monkeypatch
):
    redis, settings = live_redis
    spawned = []

    class Process:
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout=None):
            return self.returncode

    def spawn(command, **kwargs):
        assert command[1:3] == ["-m", "streaming.producer"]
        process = Process()
        spawned.append(process)
        return process

    monkeypatch.setattr(
        control,
        "subprocess",
        SimpleNamespace(**{**vars(control.subprocess), "Popen": spawn}),
    )
    redis.xgroup_create(EVENTS_STREAM, GROUP, "0-0", mkstream=True)
    redis.set(CONSUMER_HEARTBEAT_KEY, "test-consumer", ex=30)
    with TestClient(create_app(settings)) as client:
        started = client.post("/stream/start")
        assert started.status_code == 200
        assert started.json() == {
            "state": "running",
            "events_produced": 0,
            "consumer_lag": 0,
        }
        second = client.post("/stream/start")
        assert second.status_code == 409
        assert second.json()["code"] == "producer_running"
        assert len(spawned) == 1
        redis.xadd(EVENTS_STREAM, {"sequence": 0})
        assert client.get("/stream/status").json() == {
            "state": "running",
            "events_produced": 1,
            "consumer_lag": 1,
        }
        assert client.post("/stream/stop").json() == {
            "state": "stopped",
            "events_produced": 1,
            "consumer_lag": 1,
        }
        assert spawned[0].poll() is not None
        redis.delete(CONSUMER_HEARTBEAT_KEY)
        assert redis.xinfo_groups(EVENTS_STREAM)[0]["lag"] == 1
        assert client.get("/stream/status").json() == {
            "state": "stopped",
            "events_produced": 1,
            "consumer_lag": None,
        }
        assert client.post("/stream/stop").json()["consumer_lag"] is None


def test_api_and_shared_read_helpers_do_not_import_test_data_loaders():
    forbidden = {
        "drift.detector",
        "drift.experiment",
        "models.lagged",
        "models.train",
        "models.windows",
        "simulator.generate",
        "streaming.benchmark",
        "streaming.consumer",
        "streaming.producer",
        "split_events",
        "generate_events",
    }
    for module in (service, control, schemas, checkpoint_module, keys):
        tree = ast.parse(inspect.getsource(module))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imported.update(alias.name for alias in node.names)
        assert imported.isdisjoint(forbidden), (module.__name__, imported & forbidden)


def test_read_endpoints_only_access_saved_reports_and_stream_state(
    live_redis, monkeypatch
):
    redis, settings = live_redis
    _write_score(redis, 6, True)
    redis.set(LAST_FLAG_KEY, "2025-01-07T00:03:00Z")
    redis.xgroup_create(EVENTS_STREAM, GROUP, "0-0", mkstream=True)
    redis.set(CONSUMER_HEARTBEAT_KEY, "test-consumer", ex=30)
    saved_paths = {settings.evaluation_file, settings.benchmark_file}
    evaluation = json.loads(settings.evaluation_file.read_text(encoding="utf-8"))
    benchmarks = json.loads(settings.benchmark_file.read_text(encoding="utf-8"))
    requests = create_app(settings)

    def forbidden(*args, **kwargs):
        pytest.fail("an API read tried to load inputs, score, or run detection")

    with TestClient(requests) as client:
        connection = requests.state.redis
        read_bytes, load_profile = Path.read_bytes, np.load
        execute, pipeline = connection.execute_command, connection.pipeline
        disk_reads = []
        allowed_commands = {
            ("PING", None),
            ("XREVRANGE", SCORES_STREAM),
            ("XREVRANGE", DRIFT_STREAM),
            ("GET", LAST_FLAG_KEY),
            ("GET", run_state_key("api-test")),
            ("GET", CONSUMER_HEARTBEAT_KEY),
            ("EXISTS", CONSUMER_HEARTBEAT_KEY),
            ("XLEN", EVENTS_STREAM),
            ("EXISTS", EVENTS_STREAM),
            ("XINFO GROUPS", EVENTS_STREAM),
        }

        def read_only_report(path):
            assert path in saved_paths
            disk_reads.append(path)
            return read_bytes(path)

        def read_only_profile(path, *args, **kwargs):
            assert path == settings.drift_profile
            disk_reads.append(path)
            return load_profile(path, *args, **kwargs)

        def check_command(name, key=None, *args):
            assert (name, key) in allowed_commands

        def redis_read(*args, **kwargs):
            check_command(*args)
            return execute(*args, **kwargs)

        def redis_read_batch(*args, **kwargs):
            batch = pipeline(*args, **kwargs)
            run = batch.execute

            def audited_execute(*args, **kwargs):
                for command, _ in batch.command_stack:
                    check_command(*command)
                return run(*args, **kwargs)

            batch.execute = audited_execute
            return batch

        with monkeypatch.context() as guard:
            guard.setattr(Path, "read_bytes", read_only_report)
            guard.setattr(np, "load", read_only_profile)
            guard.setattr(connection, "execute_command", redis_read)
            guard.setattr(connection, "pipeline", redis_read_batch)
            guard.setattr(torch, "load", forbidden)
            guard.setattr(windows, "split_events", forbidden)
            guard.setattr(generate, "generate_events", forbidden)
            for name in (
                "split_events",
                "generate_events",
                "_report",
                "endpoint_errors",
                "score_spans",
            ):
                guard.setattr(lagged, name, forbidden)
            guard.setattr(Detector, "observe", forbidden)
            assert client.get("/health").status_code == 200
            assert client.get("/scores/recent").json()[0]["sequence"] == 6
            assert client.get("/alerts/recent").json()[0]["alert"] is True
            assert (
                client.get("/drift/status").json()["last_flagged_time"]
                == "2025-01-07T00:03:00Z"
            )
            assert client.get("/evaluation/results").json() == evaluation
            assert client.get("/benchmarks").json() == benchmarks
            assert client.get("/stream/status").json()["state"] == "stopped"
        assert set(disk_reads) == saved_paths | {settings.drift_profile}
