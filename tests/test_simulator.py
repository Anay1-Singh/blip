import numpy as np
import pandas as pd

from simulator.generate import generate_events


def test_simulator_is_reproducible() -> None:
    events = generate_events(length=720, anomaly_rate=0.15, seed=42)
    repeat = generate_events(length=720, anomaly_rate=0.15, seed=42)

    pd.testing.assert_frame_equal(events, repeat)
    assert events["timestamp"].iloc[0] == pd.Timestamp("2025-01-01T00:00:00Z")
    assert events["timestamp"].diff().iloc[1:].eq(pd.Timedelta(minutes=1)).all()


def test_labels_match_injected_anomalies() -> None:
    clean = generate_events(length=720, anomaly_rate=0.0, seed=42)
    events = generate_events(length=720, anomaly_rate=0.15, seed=42)
    delta_a = events["feature_a"] - clean["feature_a"]
    delta_b = events["feature_b"] - clean["feature_b"]

    normal = np.isclose(delta_a, 0.0) & np.isclose(delta_b, 0.0)
    spikes = np.isclose(delta_a, 5.0) & np.isclose(delta_b, 5.0)
    shifts = np.isclose(delta_a, 2.5) & np.isclose(delta_b, 2.5)
    breaks = (
        np.isclose(delta_a, 0.0)
        & np.isclose(delta_b, -2.0 * clean["feature_a"])
        & ~normal
    )

    np.testing.assert_array_equal(events["anomaly_type"].eq("normal"), normal)
    np.testing.assert_array_equal(events["anomaly_type"].eq("spike"), spikes)
    np.testing.assert_array_equal(events["anomaly_type"].eq("level_shift"), shifts)
    np.testing.assert_array_equal(
        events["anomaly_type"].eq("correlation_break"), breaks
    )
    np.testing.assert_array_equal(events["is_anomaly"], ~normal)
    assert spikes.sum() == shifts.sum() == breaks.sum() == 36
    assert np.any(shifts[:-1] & shifts[1:])
