"""Retrain a candidate on recent normal spans and enforce the holdout gate."""

import hashlib
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models.autoencoder import LaggedAutoencoder
from models.checkpoint import verified_checkpoint
from models.lagged import (
    _fit_model,
    _load_model,
    build_spans,
    endpoint_errors,
)
from models.train import DEVICE, Normalizer, calibrate_threshold

RECENT_NORMAL_EVENTS = 2880


@dataclass(frozen=True)
class RetrainingResult:
    """Evidence and active checkpoint from the recent holdout gate."""

    old_loss: float
    new_loss: float
    old_sha256: str
    new_sha256: str
    accepted: bool
    active_checkpoint: str
    candidate_checkpoint: str
    normal_events: int
    training_normal_events: int
    validation_normal_events: int
    calibration_spans: int
    threshold: float


def retrain_recent(
    events_to_alarm: pd.DataFrame,
    old_path: Path,
    old_sha256: str,
    candidate_path: Path,
    normal_events: int = RECENT_NORMAL_EVENTS,
) -> RetrainingResult:
    """Fit on recent labeled adaptation data through the alarm, then gate on its own holdout."""
    if normal_events < 5:
        raise ValueError("need at least five normal events for the recent split")
    if candidate_path.resolve() == old_path.resolve():
        raise ValueError("candidate checkpoint must have a separate path")
    checkpoint, config, old_model = _load_model(
        io.BytesIO(verified_checkpoint(old_path, old_sha256))
    )
    normal_rows = np.flatnonzero(~events_to_alarm["is_anomaly"].to_numpy(dtype=bool))
    if len(normal_rows) < normal_events:
        raise ValueError(
            f"need {normal_events} labeled normal events before retraining"
        )
    recent = normal_rows[-normal_events:]
    training_count = normal_events * 4 // 5
    split_at = recent[training_count]
    # Keep anomaly rows as gap markers so dropping one cannot join unrelated contexts.
    normalizer = Normalizer(**checkpoint["normalizer"])
    training = build_spans(
        events_to_alarm.iloc[recent[0] : split_at], normalizer, config.lag
    )
    validation = build_spans(events_to_alarm.iloc[split_at:], normalizer, config.lag)
    torch.manual_seed(config.training_seed)
    new_model = LaggedAutoencoder(config.lag, config.hidden, config.latent).to(DEVICE)
    best_epoch, best_loss = _fit_model(new_model, training, validation, config)

    mask = validation.entirely_normal
    # Score identical batches on the original training scale for both models.
    old_scores = endpoint_errors(old_model, validation.values, config.batch_size)
    new_scores = endpoint_errors(new_model, validation.values, config.batch_size)
    old_loss = float(old_scores[mask].mean(dtype=np.float64) / old_model.feature_count)
    new_loss = float(new_scores[mask].mean(dtype=np.float64) / new_model.feature_count)
    accepted = (
        math.isfinite(old_loss) and math.isfinite(new_loss) and new_loss < old_loss
    )
    threshold = calibrate_threshold(new_scores, validation)
    with candidate_path.open("xb") as output:
        torch.save(
            {
                **checkpoint,
                "model_state": new_model.state_dict(),
                "best_epoch": best_epoch,
                "best_validation_mse": best_loss,
                "threshold": threshold,
                "calibration_count": int(mask.sum()),
            },
            output,
        )
    verified_checkpoint(old_path, old_sha256)
    new_sha256 = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
    return RetrainingResult(
        old_loss=old_loss,
        new_loss=new_loss,
        old_sha256=old_sha256.lower(),
        new_sha256=new_sha256,
        accepted=accepted,
        active_checkpoint=str((candidate_path if accepted else old_path).resolve()),
        candidate_checkpoint=str(candidate_path.resolve()),
        normal_events=normal_events,
        training_normal_events=training_count,
        validation_normal_events=normal_events - training_count,
        calibration_spans=int(mask.sum()),
        threshold=threshold,
    )
