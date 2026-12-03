"""Threshold-based and ranking metrics for anomaly scorers."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _binary_scores(
    labels: ArrayLike, scores: ArrayLike
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or scores.shape != labels.shape:
        raise ValueError(
            "labels and scores must be one-dimensional and have the same length"
        )
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("labels must contain only Boolean or binary values")
    return labels.astype(bool), scores


def classification_metrics(
    labels: ArrayLike, scores: ArrayLike, threshold: float
) -> dict[str, float]:
    """Return precision, recall, and F1 for scores at or above the threshold.

    Labels must be Boolean or binary values in the same order as the scores.
    A metric with a zero denominator is returned as zero.
    """
    actual, scores = _binary_scores(labels, scores)
    if np.isnan(threshold) or np.isnan(scores).any():
        raise ValueError("scores and threshold must not contain NaN")

    predicted = scores >= threshold
    true_positives = np.count_nonzero(predicted & actual)
    predicted_count = np.count_nonzero(predicted)
    actual_count = np.count_nonzero(actual)
    total = predicted_count + actual_count
    return {
        "precision": true_positives / predicted_count if predicted_count else 0.0,
        "recall": true_positives / actual_count if actual_count else 0.0,
        "f1": 2 * true_positives / total if total else 0.0,
    }


def roc_auc(labels: ArrayLike, scores: ArrayLike) -> float | None:
    """Return raw-score ROC-AUC, or None when either class is absent."""
    actual, scores = _binary_scores(labels, scores)
    if np.isnan(scores).any():
        raise ValueError("scores must not contain NaN")

    positives = scores[actual]
    negatives = np.sort(scores[~actual])
    if not len(positives) or not len(negatives):
        return None

    lower = np.searchsorted(negatives, positives, side="left")
    upper = np.searchsorted(negatives, positives, side="right")
    # Count one win per lower negative score and half a win per tie.
    return float((lower + upper).sum() / (2 * len(positives) * len(negatives)))
