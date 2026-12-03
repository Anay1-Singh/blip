import hashlib
from dataclasses import asdict

import numpy as np
import torch

from drift import retrain
from drift.detector import Detector, Reference, Settings, training_reference
from models.autoencoder import LaggedAutoencoder
from models.lagged import LaggedConfig
from models.train import Normalizer
from simulator.generate import generate_events, inject_level_drift


def _decisions(values, window=20, consecutive=3):
    reference = np.linspace(-1, 1, 20)
    detector = Detector(
        Settings(window, 0.01, consecutive),
        Reference(np.column_stack([reference, reference]), reference),
    )
    return [detector.observe(value, value, value) for value in values]


def test_drift_is_causal_and_fires_once_after_K_consecutive_flags():
    normal = np.tile(np.linspace(-1, 1, 20), 3)
    base = np.r_[normal, np.full(40, 10.0)]
    bounded = _decisions(base)
    first_flag = next(
        i for i, row in enumerate(bounded) if row is not None and row.flagged
    )
    assert not any(row is not None and row.alarm for row in bounded[: first_flag + 2])
    assert bounded[first_flag + 2].alarm
    assert sum(row is not None and row.alarm for row in bounded) == 1
    changed = base.copy()
    changed[first_flag + 3 :] = -1e6
    assert _decisions(changed)[: first_flag + 3] == bounded[: first_flag + 3]
    assert not any(row is not None and row.alarm for row in _decisions(normal))


def test_training_reference_is_independent_of_validation_and_test():
    events = generate_events(120, 0.02, 42)
    original = training_reference(events)
    changed = events.copy()
    changed.loc[72:, ["feature_a", "feature_b"]] = 1e6
    np.testing.assert_array_equal(training_reference(changed), original)
    np.testing.assert_array_equal(
        original, events.loc[:71, ["feature_a", "feature_b"]].to_numpy()
    )


def test_feature_a_level_shift_is_detectable_and_does_not_modify_labels():
    events = generate_events(140, 0, 42)
    events["feature_a"] = events["feature_b"] = np.tile(np.linspace(-1, 1, 20), 7)
    shifted = inject_level_drift(events, onset=60, shift=6.0)
    assert shifted["is_anomaly"].equals(events["is_anomaly"])
    reference = Reference(
        events.iloc[:40][["feature_a", "feature_b"]].to_numpy(), np.ones(40)
    )

    def emitted_alarms(frame):
        detector = Detector(Settings(20, 0.01, 3), reference)
        for index, row in enumerate(frame.itertuples(index=False)):
            decision = detector.observe(row.feature_a, row.feature_b, 1.0)
            if decision is not None and decision.alarm:
                yield index, decision

    index, alarm = next(emitted_alarms(shifted))
    assert 60 <= index < 80
    assert alarm.feature_a_p < 0.005
    assert alarm.score_p == 1.0
    assert not list(emitted_alarms(events))


def test_score_drift_can_alarm_without_input_drift():
    values = np.linspace(-1, 1, 20)
    detector = Detector(
        Settings(20, 0.01, 3), Reference(np.column_stack([values, values]), values)
    )
    decisions = [detector.observe(x, x, 10.0) for x in np.tile(values, 2)]
    first = next(row for row in decisions if row is not None and row.alarm)
    assert first.feature_a_p == first.feature_b_p == 1.0
    assert first.score_p < 0.005


def test_retraining_rejects_equal_holdout_loss_and_keeps_frozen_checkpoint(
    tmp_path, monkeypatch
):
    config = LaggedConfig(lag=6, hidden=32, latent=2, learning_rate=0.00025)
    torch.manual_seed(config.training_seed)
    original_model = LaggedAutoencoder(config.lag, config.hidden, config.latent)
    old_path = tmp_path / "old.pt"
    candidate = tmp_path / "candidate.pt"
    torch.save(
        {
            "config": asdict(config),
            "model_state": original_model.state_dict(),
            "normalizer": asdict(Normalizer([0.0, 0.0], [1.0, 1.0])),
            "threshold": 1.0,
        },
        old_path,
    )
    old_bytes = old_path.read_bytes()
    old_hash = hashlib.sha256(old_bytes).hexdigest()

    def unchanged_model(model, training, validation, config):
        model.load_state_dict(original_model.state_dict())
        return 1, 0.0

    monkeypatch.setattr(retrain, "_fit_model", unchanged_model)
    events = generate_events(140, 0.02, 42)
    result = retrain.retrain_recent(
        events, old_path, old_hash, candidate, normal_events=100
    )
    assert result.old_loss == result.new_loss
    assert not result.accepted
    assert result.active_checkpoint == str(old_path)
    assert old_path.read_bytes() == old_bytes
    assert result.new_sha256 == hashlib.sha256(candidate.read_bytes()).hexdigest()
    assert (result.training_normal_events, result.validation_normal_events) == (80, 20)
