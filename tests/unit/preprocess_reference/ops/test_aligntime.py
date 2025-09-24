import numpy as np
import pandas as pd

from flowanalyzer.preprocess_reference.ops import aligntime as mut

# -------------------- Utility: filter_by_time_range --------------------


def _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h"):
    times = pd.date_range(start=start, periods=n, freq=freq)
    return pd.DataFrame(
        {
            "ts": times,
            "val": np.arange(n),
        }
    )


def test_get_time_windowed_data_start_only():
    df = _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h")
    start_time = "2025-01-01T02:00:00Z"
    out = mut.get_time_windowed_data(df, time_column="ts", start_time=start_time, end_time=None)
    assert out["ts"].min() == pd.to_datetime(start_time)
    assert len(out) == 3


def test_get_time_windowed_data_end_only():
    df = _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h")
    end_time = "2025-01-01T02:00:00Z"
    out = mut.get_time_windowed_data(df, time_column="ts", start_time=None, end_time=end_time)
    assert out["ts"].max() == pd.to_datetime(end_time)
    assert len(out) == 3


def test_get_time_windowed_data_start_and_end():
    df = _make_time_df(n=7, start="2025-01-01T00:00:00Z", freq="h")
    start_time = "2025-01-01T01:00:00Z"
    end_time = "2025-01-01T03:00:00Z"
    out = mut.get_time_windowed_data(df, time_column="ts", start_time=start_time, end_time=end_time)
    assert out["ts"].min() == pd.to_datetime(start_time)
    assert out["ts"].max() == pd.to_datetime(end_time)
    assert len(out) == 3


def test_compute_unix_timestamp():
    df = _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h")
    out = mut.compute_unix_timestamp(df, time_column="ts", timezone="UTC")
    assert "unix_timestamp" in out.columns
    assert all(out["unix_timestamp"] == (out["ts"].astype(np.int64) // 10**9))
