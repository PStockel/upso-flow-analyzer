from unittest.mock import MagicMock

import pandas as pd

from flowanalyzer.preprocess_reference.ops import group as group_ops


class DummyConfig:
    def __init__(self, time_column=None, time_group=None, columns=None):
        self.time_column = time_column
        self.time_group = time_group
        self.columns = columns

    def __bool__(self):
        return True


def test_group_reference_df():
    context = MagicMock()
    df = pd.DataFrame(
        {"date": pd.to_datetime(["2025-01-01", "2025-02-01"]), "A": [1, 2], "B": [3, 4]}
    )
    params = DummyConfig(time_column="date", time_group="year_month")
    result = group_ops.group_reference_data(
        reference_data=df, grouping_config=params, prefix="prefix", logger=context.logger
    )
    assert isinstance(result, dict)


def test_group_by_year_month():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-02-01"])})
    result = group_ops.group_by_time(df, "date", "year_month", "prefix")
    assert isinstance(result, dict)
    assert len(result) == 2  # Two months should be created


def test_group_by_year():
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2026-01-01"])})
    result = group_ops.group_by_time(df, "date", "year", "prefix")
    assert isinstance(result, dict)
    assert len(result) == 2  # Two years should be created


def test_group_by_columns():
    df = pd.DataFrame({"A": [1, 2], "B": [3, 4]})
    # Use a lambda for group_keys as in the implementation
    result = group_ops.group_by_columns(df, lambda df: ["g1", "g2"])
    assert isinstance(result, dict)
