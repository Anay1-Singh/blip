import pandas as pd
import pytest

from baselines.metrics import classification_metrics, roc_auc
from baselines.rolling_zscore import rolling_zscore


def test_rolling_scores_use_only_prior_events() -> None:
    features = pd.DataFrame({"a": [0, 2, 4, 6, 20, 8], "b": [10, 12, 14, 18, 16, 19]})

    scores = rolling_zscore(features, window=2)

    # Row 3's largest score is (18 - 13) / 1 using feature b's prior values, 12 and 14.
    assert scores.tolist() == pytest.approx([0, 0, 3, 5, 15, 2])
    pd.testing.assert_series_equal(
        rolling_zscore(features.iloc[:4], window=2), scores.iloc[:4]
    )


def test_baseline_f1_matches_hand_calculation() -> None:
    features = pd.DataFrame({"a": [0, 2, 4, 6, 20, 8]})
    labels = [False, False, False, True, False, True]

    scores = rolling_zscore(features, window=2)
    result = classification_metrics(labels, scores, threshold=3.0)

    # Rows 2, 3, and 4 are flagged, giving one TP, two FPs, and one FN.
    assert result == pytest.approx({"precision": 1 / 3, "recall": 1 / 2, "f1": 2 / 5})


def test_roc_auc_counts_ties_with_infinite_scores_and_requires_both_classes() -> None:
    scores = [0.0, 0.0, float("inf"), float("inf")]

    assert roc_auc([0, 1, 0, 1], scores) == pytest.approx(0.5)
    assert roc_auc([0, 0, 0, 0], scores) is None
