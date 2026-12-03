"""Shared causal KS detector and its frozen references."""

import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import ks_2samp

from models.train import FEATURES
from models.windows import split_events


@dataclass(frozen=True)
class Settings:
    """Number of events, per-family significance level, and alarm streak."""

    window: int = 240
    alpha: float = 0.01
    consecutive: int = 3

    def __post_init__(self) -> None:
        if self.window < 2 or not 0 < self.alpha < 1 or self.consecutive < 1:
            raise ValueError("need window >= 2, 0 < alpha < 1, and consecutive >= 1")


@dataclass(frozen=True)
class Reference:
    """Raw training features and scores from the reserved validation slice."""

    inputs: NDArray[np.float64]
    scores: NDArray[np.float64]


def training_reference(events: pd.DataFrame) -> NDArray[np.float64]:
    """Copy the raw feature reference from the chronological training split only."""
    training, _, _ = split_events(events)
    return training[list(FEATURES)].to_numpy(dtype=np.float64, copy=True)


@dataclass(frozen=True)
class Profile:
    """Detector settings and reference values tied to one frozen scorer."""

    settings: Settings
    reference: Reference
    checkpoint_sha256: str

    def save(self, path: Path) -> None:
        """Persist the locked validation choice and its unchanged reference arrays."""
        with path.open("xb") as output:
            np.savez(
                output,
                settings=json.dumps(asdict(self.settings)),
                inputs=self.reference.inputs,
                scores=self.reference.scores,
                checkpoint_sha256=self.checkpoint_sha256,
            )

    @classmethod
    def load(cls, path: Path) -> "Profile":
        """Load a previously locked profile without fitting anything."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                Settings(**json.loads(str(data["settings"]))),
                Reference(data["inputs"], data["scores"]),
                str(data["checkpoint_sha256"]),
            )

    def identity(self) -> str:
        """Identify the settings and exact references for crash recovery."""
        digest = hashlib.sha256(self.checkpoint_sha256.encode())
        digest.update(json.dumps(asdict(self.settings), sort_keys=True).encode())
        digest.update(self.reference.inputs.tobytes())
        digest.update(self.reference.scores.tobytes())
        return digest.hexdigest()


@dataclass(frozen=True)
class Decision:
    """KS evidence and alarm state for one evaluation."""

    feature_a_p: float
    feature_b_p: float
    score_p: float | None
    flagged: bool
    alarm: bool


class Detector:
    """Evaluate each trailing event window and emit one alarm per flagged streak."""

    def __init__(
        self,
        settings: Settings,
        reference: Reference,
        history: list[tuple[float, float, float | None]] | None = None,
        streak: int = 0,
    ) -> None:
        self.settings = settings
        self.reference = reference
        self.history = deque(history or (), maxlen=settings.window)
        self.streak = streak

    def observe(
        self, feature_a: float, feature_b: float, score: float | None
    ) -> Decision | None:
        """Read the current event and score, then decide using only the buffered past."""
        self.history.append((feature_a, feature_b, score))
        if len(self.history) < self.settings.window:
            return None

        recent = np.asarray(self.history, dtype=np.float64)
        a_p, b_p = (
            float(
                ks_2samp(
                    recent[:, i], self.reference.inputs[:, i], method="asymp"
                ).pvalue
            )
            for i in range(2)
        )
        score_p = None
        if np.isfinite(recent[:, 2]).all():
            score_p = float(
                ks_2samp(recent[:, 2], self.reference.scores, method="asymp").pvalue
            )
        cutoff = self.settings.alpha / 2
        flagged = min(a_p, b_p, score_p if score_p is not None else 1.0) < cutoff
        self.streak = self.streak + 1 if flagged else 0
        return Decision(
            a_p, b_p, score_p, flagged, self.streak == self.settings.consecutive
        )
