"""Run the existing Blip application on the container's private interface."""

import os
from pathlib import Path

import uvicorn

from api.app import Settings, create_app


def main() -> None:
    """Start the shared application with the artifacts packaged in the image."""
    artifacts = Path("/opt/blip/artifacts")
    settings = Settings(
        checkpoint=artifacts / "run-15.pt",
        drift_profile=artifacts / "drift-profile.npz",
        redis_url=os.environ["BLIP_REDIS_URL"],
        labels_dir=Path("/var/lib/blip/labels"),
    )
    uvicorn.run(create_app(settings), host="0.0.0.0", port=8000, workers=1)


if __name__ == "__main__":
    main()
