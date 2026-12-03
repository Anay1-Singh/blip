from dataclasses import asdict

import numpy as np
import pandas as pd
import torch

from models import lagged
from models.autoencoder import LaggedAutoencoder
from models.train import Normalizer


def _events(features: np.ndarray, anomaly_row: int | None = None) -> pd.DataFrame:
    rows = pd.DataFrame(features, columns=["feature_a", "feature_b"])
    rows["is_anomaly"] = False
    if anomaly_row is not None:
        rows.loc[anomaly_row, "is_anomaly"] = True
    return rows


def test_lagged_decoder_outputs_ten_values_and_predicts_two_features():
    model = LaggedAutoencoder()
    context = torch.zeros(3, 10)

    assert model(context).shape == (3, 10)
    assert model.predict(context).shape == (3, 2)
    torch.testing.assert_close(
        model.predict(context), model(context).reshape(3, 5, 2).mean(dim=1)
    )


def test_lagged_prediction_and_endpoint_score_are_causal():
    model = LaggedAutoencoder()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.05)
    normalizer = Normalizer([0.0, 0.0], [1.0, 1.0])
    features = np.arange(24, dtype=np.float32).reshape(-1, 2) / 10
    changed_target = features.copy()
    changed_target[5] += 10
    changed_future = features.copy()
    changed_future[6:] *= -7
    changed_past = features.copy()
    changed_past[4] += 10

    def first_prediction_and_score(values):
        spans = lagged.build_spans(_events(values), normalizer, lag=5)
        assert spans.end_rows[0] == 5
        with torch.inference_mode():
            prediction, _ = lagged._predict_target(
                model, torch.from_numpy(spans.values[:1])
            )
        return prediction, lagged.endpoint_errors(model, spans.values, batch_size=4)[0]

    prediction, score = first_prediction_and_score(features)
    target_prediction, target_score = first_prediction_and_score(changed_target)
    future_prediction, future_score = first_prediction_and_score(changed_future)
    past_prediction, _ = first_prediction_and_score(changed_past)

    assert torch.equal(target_prediction, prediction)
    assert target_score > score
    assert torch.equal(future_prediction, prediction)
    assert future_score == score
    assert not torch.equal(past_prediction, prediction)


def test_point_spike_scores_only_the_current_target_error():
    model = LaggedAutoencoder()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    features = np.zeros((10, 2), dtype=np.float32)
    features[7] = [5, -3]
    normalizer = Normalizer([0.0, 0.0], [1.0, 1.0])
    spans = lagged.build_spans(_events(features, anomaly_row=7), normalizer, lag=5)

    assert spans.end_rows.tolist() == [5, 6, 7, 8, 9]
    assert spans.normal_end.tolist() == [True, True, False, True, True]
    assert spans.entirely_normal.tolist() == [True, True, False, False, False]
    assert lagged.endpoint_errors(model, spans.values, batch_size=4).tolist() == [
        0,
        0,
        34,
        0,
        0,
    ]


def test_lagged_training_and_calibration_are_independent_of_test(monkeypatch, tmp_path):
    config = lagged.LaggedConfig(
        length=180, epochs=2, hidden=8, latent=2, training_seed=43
    )
    time = np.arange(config.length)
    events = _events(np.column_stack([np.sin(time / 10), np.cos(time / 10)]))

    def generate(length, anomaly_rate, seed):
        assert length == len(events)
        assert seed == config.data_seed == 42
        return events

    monkeypatch.setattr(lagged, "generate_events", generate)
    original_path = tmp_path / "original.pt"
    changed_path = tmp_path / "changed.pt"
    lagged.train(config, original_path)
    test_start = config.length * 4 // 5
    events.loc[test_start:, ["feature_a", "feature_b"]] = 1e6
    events.loc[test_start:, "is_anomaly"] = True
    lagged.train(config, changed_path)

    original = torch.load(original_path, weights_only=True)
    changed = torch.load(changed_path, weights_only=True)
    assert original["threshold"] == changed["threshold"]
    assert original["calibration_count"] == changed["calibration_count"] == 31
    assert original["normalizer"] == changed["normalizer"]
    for key, weights in original["model_state"].items():
        assert torch.equal(changed["model_state"][key], weights)


def test_precision_cutoff_is_independent_of_test_values_and_labels(
    monkeypatch, tmp_path
):
    config = lagged.LaggedConfig(length=100, lag=6)
    events = _events(np.zeros((config.length, 2), dtype=np.float32))
    events.loc[66, "feature_a"] = 4
    events.loc[68:72, "feature_a"] = [2, 3, 4, 5, 6]
    events.loc[68:72, "is_anomaly"] = True
    model = LaggedAutoencoder(config.lag, config.hidden, config.latent)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    checkpoint_path = tmp_path / "frozen.pt"
    torch.save(
        {
            "config": asdict(config),
            "model_state": model.state_dict(),
            "normalizer": asdict(Normalizer([0.0, 0.0], [1.0, 1.0])),
            "threshold": 1.0,
        },
        checkpoint_path,
    )
    monkeypatch.setattr(lagged, "generate_events", lambda *_: events)

    original = lagged.validation_precision_cutoff(checkpoint_path)
    events.loc[80:, ["feature_a", "feature_b"]] = 1e6
    events.loc[80:, "is_anomaly"] = True
    changed = lagged.validation_precision_cutoff(checkpoint_path)

    assert original == changed == 4.0
