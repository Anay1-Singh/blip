"""Check API readiness or the shared scoring consumer's Redis heartbeat."""

import json
import os
import sys
from urllib.request import urlopen

from redis import Redis
from redis.exceptions import RedisError

from streaming.keys import CONSUMER_HEARTBEAT_KEY


def main(service: str) -> bool:
    """Return whether the selected service is ready."""
    if service == "api":
        with urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
            payload = json.load(response)
        return (
            payload["status"] == "ok"
            and payload["checkpoint_verified"] is True
            and payload["redis_reachable"] is True
        )
    if service == "consumer":
        with Redis.from_url(os.environ["BLIP_REDIS_URL"], socket_timeout=2) as redis:
            return redis.pttl(CONSUMER_HEARTBEAT_KEY) > 0
    return False


if __name__ == "__main__":
    try:
        ready = main(sys.argv[1])
    except (OSError, RedisError, ValueError):
        ready = False
    sys.exit(0 if ready else 1)
