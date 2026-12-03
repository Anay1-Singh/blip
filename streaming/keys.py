"""Redis names shared by producers, consumers, and the read API."""

DEFAULT_REDIS_URL = "redis://127.0.0.1:6379/0"
EVENTS_STREAM = "blip:events"
SCORES_STREAM = "blip:scores"
DRIFT_STREAM = "blip:drift"
LAST_FLAG_KEY = "blip:drift:last_flag"
GROUP = "blip:scoring"
CONSUMER_HEARTBEAT_KEY = "blip:scoring:heartbeat"
WORKER = "ordered-worker"


def run_state_key(run_id: str) -> str:
    """Return the rolling state key for a run."""
    return f"blip:state:{run_id}"
