"""Chronological splitting and causal window construction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray


@dataclass(frozen=True)
class Windows:
    """Flattened inputs and labels aligned with each window's final event."""

    values: NDArray[np.float32]
    end_rows: NDArray[np.intp]
    entirely_normal: NDArray[np.bool_]
    normal_end: NDArray[np.bool_]


def split_events(
    events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split ordered events at the 60% and 80% row boundaries."""
    train_end = len(events) * 3 // 5
    validation_end = len(events) * 4 // 5
    return (
        events.iloc[:train_end],
        events.iloc[train_end:validation_end],
        events.iloc[validation_end:],
    )


def build_windows(
    features: NDArray[np.float32],
    is_anomaly: NDArray[np.bool_],
    window_size: int,
) -> Windows:
    """Build row-major windows ending at each eligible row in one split."""
    if window_size < 1:
        raise ValueError("window_size must be positive")
    if features.ndim != 2 or is_anomaly.shape != (len(features),):
        raise ValueError("features and anomaly labels must align by row")
    if len(features) < window_size:
        return Windows(
            np.empty((0, window_size * features.shape[1]), dtype=np.float32),
            np.empty(0, dtype=np.intp),
            np.empty(0, dtype=bool),
            np.empty(0, dtype=bool),
        )

    frames = sliding_window_view(features, window_size, axis=0).swapaxes(1, 2)
    end_rows = np.arange(window_size - 1, len(features), dtype=np.intp)
    return Windows(
        frames.reshape(len(frames), -1).copy(),
        end_rows,
        ~sliding_window_view(is_anomaly, window_size).any(axis=1),
        ~is_anomaly[end_rows],
    )
