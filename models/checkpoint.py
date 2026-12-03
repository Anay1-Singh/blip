"""Read-only integrity check shared by the scoring processes and API."""

import hashlib
from pathlib import Path


def verified_checkpoint(path: Path, expected_sha256: str) -> bytes:
    """Read and verify the exact bytes of a checkpoint before use."""
    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256.lower():
        raise ValueError(
            f"checkpoint SHA-256 mismatch: expected {expected_sha256}, got {actual}"
        )
    return payload
