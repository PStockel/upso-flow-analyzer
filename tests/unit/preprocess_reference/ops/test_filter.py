import numpy as np
import pandas as pd

from flowanalyzer.preprocess_reference.ops import filter as mut

# -------------------- Utility: drop_specified_columns --------------------


def test_drop_specified_columns_case_insensitive_and_ignore_missing():
    df = pd.DataFrame({"A": [1], "b": [2], "C": [3]})
    out = mut.drop_specified_columns(df, columns_to_remove=["a", "X"])
    # "A" should be dropped case-insensitively; "X" ignored
    assert list(out.columns) == ["b", "C"]
    # original not modified
    assert list(df.columns) == ["A", "b", "C"]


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
    out = mut.filter_by_time_range(df, time_col="ts", start_time=start_time, end_time=None)
    assert out["ts"].min() == pd.to_datetime(start_time)
    assert len(out) == 3


def test_filter_by_time_range_end_only_expected_behavior():
    df = _make_time_df(n=5, start="2025-01-01T00:00:00Z", freq="h")
    end_time = "2025-01-01T02:00:00Z"
    out = mut.filter_by_time_range(df, time_col="ts", start_time=None, end_time=end_time)
    assert out["ts"].max() == pd.to_datetime(end_time)
    assert len(out) == 3


def test_filter_by_time_range_start_and_end_expected_behavior():
    df = _make_time_df(n=7, start="2025-01-01T00:00:00Z", freq="h")
    start_time = "2025-01-01T01:00:00Z"
    end_time = "2025-01-01T03:00:00Z"
    out = mut.filter_by_time_range(df, time_col="ts", start_time=start_time, end_time=end_time)
    assert out["ts"].min() == pd.to_datetime(start_time)
    assert out["ts"].max() == pd.to_datetime(end_time)
    assert len(out) == 3


# -------------------- Utility: filter_by_attributes_rules --------------------


def test_filter_by_attributes_rules_non_null_and_invalid_values():
    df = pd.DataFrame(
        {
            "a": [1, None, 3, 4],
            "b": ["ok", "bad", "ok", "bad"],
            "c": [10, 20, 30, 40],
        }
    )
    out = mut.filter_by_attributes_rules(
        df, required_non_null=["a"], invalid_values_per_col={"b": ["bad"]}
    )
    # rows with a==None and b=="bad" are dropped -> keep indexes 0 and 2
    assert out.reset_index(drop=True).equals(df.loc[[0, 2]].reset_index(drop=True))
