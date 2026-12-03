import numpy as np
import pandas as pd

from models.windows import build_windows, split_events


def test_windows_end_at_the_scored_event_in_row_major_order():
    features = np.arange(10, dtype=np.float32).reshape(5, 2)
    anomalies = np.array([False, True, False, False, False])

    windows = build_windows(features, anomalies, window_size=3)

    np.testing.assert_array_equal(windows.end_rows, [2, 3, 4])
    np.testing.assert_array_equal(
        windows.values, [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9]]
    )
    np.testing.assert_array_equal(windows.entirely_normal, [False, False, True])
    np.testing.assert_array_equal(windows.normal_end, [True, True, True])


def test_window_warmup_restarts_at_each_split_boundary():
    events = pd.DataFrame(
        {"feature_a": np.arange(100, dtype=np.float32), "is_anomaly": False}
    )
    splits = split_events(events)

    assert [len(split) for split in splits] == [60, 20, 20]
    for split, start in zip(splits, [0, 60, 80], strict=True):
        windows = build_windows(
            split[["feature_a"]].to_numpy(), split["is_anomaly"].to_numpy(), 3
        )
        np.testing.assert_array_equal(windows.end_rows, np.arange(2, len(split)))
        np.testing.assert_array_equal(windows.values[0], [start, start + 1, start + 2])
        assert windows.values[-1, -1] == start + len(split) - 1
