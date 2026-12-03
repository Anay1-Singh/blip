import numpy as np
import pandas as pd
import pytest
import torch

from models import train as training
from models.autoencoder import Autoencoder
from models.windows import build_windows


def test_autoencoder_preserves_window_batch_shape():
    model = Autoencoder()
    windows = torch.zeros(5, 120)
    assert model(windows).shape == windows.shape


def test_training_calibrates_only_on_entirely_normal_validation_windows(
    monkeypatch, tmp_path
):
    events = pd.DataFrame(
        {
            "feature_a": np.arange(20, dtype=float),
            "feature_b": np.arange(20, dtype=float) * -2,
            "is_anomaly": False,
        }
    )
    # Validation rows are 12–15. The window ending at 15 contains row 14's anomaly.
    events.loc[14, "is_anomaly"] = True
    checkpoint = tmp_path / "model.pt"
    config = training.TrainConfig(length=len(events), window_size=2)
    validation_errors = np.array([[0.25, 0.75], [100, 400], [1, 2]], dtype=np.float32)
    monkeypatch.setattr(training, "generate_events", lambda *_: events)
    monkeypatch.setattr(training, "_fit_autoencoder", lambda *_: Autoencoder(4))

    def score_features(model, windows, batch_size, feature_count):
        assert feature_count == 2
        if windows.shape == (11, 4):
            return np.tile([0.5, 0.5], (11, 1))
        assert windows.shape == (3, 4)
        return validation_errors.copy()

    monkeypatch.setattr(training, "reconstruction_feature_errors", score_features)
    training.train(config, checkpoint)
    original = torch.load(checkpoint, weights_only=True)

    events.loc[16:, ["feature_a", "feature_b"]] = 1e6
    validation_errors[1:] = [[1000, 1000], [2000, 2000]]
    training.train(config, checkpoint)
    changed = torch.load(checkpoint, weights_only=True)

    assert original["raw_threshold"] == pytest.approx(1.0)
    assert original["threshold"] == pytest.approx(0.0)
    assert changed["threshold"] == original["threshold"]
    assert changed["raw_threshold"] == original["raw_threshold"]
    assert changed["calibration_count"] == original["calibration_count"] == 1
    assert changed["normalizer"] == original["normalizer"]


def test_calibration_excludes_a_normal_endpoint_with_an_anomalous_history():
    windows = build_windows(
        np.arange(5, dtype=np.float32).reshape(-1, 1),
        np.array([False, False, True, False, False]),
        window_size=2,
    )
    validation_scores = np.array([1.0, 1000.0, 750.0, 3.0], dtype=np.float32)

    assert windows.normal_end[2]
    assert training.calibrate_threshold(validation_scores, windows) == pytest.approx(
        2.98
    )


def test_feature_error_statistics_use_all_training_windows_only():
    train_windows = build_windows(
        np.array([[0, 1], [2, 3], [0, 1], [4, 5], [0, 1]], dtype=np.float32),
        np.array([0, 1, 0, 0, 0], dtype=bool),
        2,
    )
    validation_features = np.array([[8, 9], [9, 10], [10, 11]], dtype=np.float32)
    validation_labels = np.zeros(3, dtype=bool)
    validation_windows = build_windows(validation_features, validation_labels, 2)
    perturbed_windows = build_windows(validation_features * 2, validation_labels, 2)
    model = Autoencoder(4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    calibration = training._fit_score_calibration(
        model, train_windows, validation_windows, batch_size=2, feature_count=2
    )
    perturbed = training._fit_score_calibration(
        model, train_windows, perturbed_windows, batch_size=2, feature_count=2
    )

    assert calibration["error_fit_count"] == perturbed["error_fit_count"] == 4
    assert calibration["error_mean"] == perturbed["error_mean"] == pytest.approx([5, 9])
    assert calibration["error_std"] == perturbed["error_std"] == pytest.approx([3, 4])
    assert perturbed["threshold"] > calibration["threshold"]
    assert perturbed["raw_threshold"] > calibration["raw_threshold"]


def test_window_history_label_includes_the_endpoint_and_expires_after_sixty_events():
    labels = np.zeros(121, dtype=bool)
    labels[60] = True
    windows = build_windows(np.zeros((121, 2), dtype=np.float32), labels, 60)
    shared = windows.end_rows >= training.BASELINE_WINDOW

    assert windows.end_rows[shared].tolist() == list(range(60, 121))
    assert np.flatnonzero(~windows.normal_end[shared]).tolist() == [0]
    assert np.flatnonzero(~windows.entirely_normal[shared]).tolist() == list(range(60))
