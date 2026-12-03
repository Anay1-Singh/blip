"""Verify Compose startup timings, published ports, checkpoint, and app files."""

import json
import os
import sys
from datetime import datetime
from importlib.util import find_spec
from pathlib import Path

from api.app import RUN_15_SHA256
from models.checkpoint import verified_checkpoint

SERVICES = {"redis", "api", "consumer", "dashboard"}
PUBLISHED_PORTS = {"api": {"8000/tcp"}, "dashboard": {"8080/tcp"}}
PACKAGES = ("api", "baselines", "drift", "models", "simulator", "streaming")
REPORTS = {"data/evaluation.json", "data/benchmarks.json"}


def check_services(records: list[dict]) -> None:
    """Check each service's first healthy event and external port mappings."""
    containers = {}
    events = {}
    for record in records:
        if "State" in record:
            service = record["Config"]["Labels"]["com.docker.compose.service"]
            containers[service] = record
        else:
            container = record["Actor"]["ID"]
            events.setdefault(container, []).append((record["timeNano"], record["Action"]))

    assert set(containers) == SERVICES, containers.keys()
    for service, container in containers.items():
        state = container["State"]
        assert state["Health"]["Status"] == "healthy", service
        timeline = sorted(events.get(container["Id"], []))
        assert [action for _, action in timeline[:2]] == ["start", "health_status: healthy"], (
            f"{service}: startup events are incomplete. Run the verifier from a clean Compose state."
        )
        started = datetime.fromisoformat(state["StartedAt"]).timestamp()
        elapsed = timeline[1][0] / 1e9 - started
        budget = container["Config"]["Healthcheck"]["StartPeriod"] / 1e9
        assert 0 <= elapsed <= budget, (service, elapsed, budget)

        published = {
            port: bindings
            for port, bindings in container["NetworkSettings"]["Ports"].items()
            if bindings
        }
        assert set(published) == PUBLISHED_PORTS.get(service, set()), (service, published)
        assert all(
            binding["HostIp"] == "127.0.0.1"
            for bindings in published.values()
            for binding in bindings
        ), (service, published)
        print(f"{service} healthy in {elapsed:.2f}s (start period {budget:g}s), ports {published}")


def check_python_image() -> None:
    """Check that the API runtime contains only the expected application assets."""
    root = Path("/opt/blip")
    allowed = {
        "api_entrypoint.py",
        "healthcheck.py",
        "artifacts/run-15.pt",
        "artifacts/drift-profile.npz",
    }
    present = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert present == allowed, present - allowed
    for name in PACKAGES:
        package = Path(find_spec(name).origin).parent
        data = {
            p.relative_to(package).as_posix()
            for p in package.rglob("*")
            if p.is_file() and p.suffix not in {".py", ".pyc"}
        }
        assert data == (REPORTS if name == "api" else set()), (name, data)
    assert os.geteuid() != 0
    assert find_spec("pytest") is None
    assert find_spec("ruff") is None
    verified_checkpoint(root / "artifacts/run-15.pt", RUN_15_SHA256)
    print(f"API image asset inventory passed. Checkpoint SHA-256 {RUN_15_SHA256}")


if __name__ == "__main__":
    check_services([json.loads(line) for line in sys.stdin])
    check_python_image()
