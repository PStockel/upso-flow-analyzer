import numpy as np
import pandas as pd

from flowanalyzer.preprocess_reference.ops import timewindow as mut

# -------------------- Utility: filter_by_time_range --------------------


def _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h"):
    times = pd.date_range(start=start, periods=n, freq=freq)
    return pd.DataFrame(
        {
            "ts": times,
            "val": np.arange(n),
        }
    )


def test_filter_by_time_range_start_only():
    df = _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h")
    start_time = "2025-01-01T02:00:00Z"
    out = mut.select_by_time_range(df, time_col="ts", start_time=start_time, end_time=None)
    assert out["ts"].min() == pd.to_datetime(start_time)
    assert len(out) == 3


def test_filter_by_time_range_end_only_expected_behavior():
    df = _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h")
    end_time = "2025-01-01T02:00:00Z"
    out = mut.select_by_time_range(df, time_col="ts", start_time=None, end_time=end_time)
    assert out["ts"].max() == pd.to_datetime(end_time)
    assert len(out) == 3


def test_filter_by_time_range_start_and_end_expected_behavior():
    df = _make_time_df(n=7, start="2025-01-01T00:00:00Z", freq="h")
    start_time = "2025-01-01T01:00:00Z"
    end_time = "2025-01-01T03:00:00Z"
    out = mut.select_by_time_range(df, time_col="ts", start_time=start_time, end_time=end_time)
    assert out["ts"].min() == pd.to_datetime(start_time)
    assert out["ts"].max() == pd.to_datetime(end_time)
    assert len(out) == 3
