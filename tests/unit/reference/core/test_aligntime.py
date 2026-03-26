"""Tests for time alignment and Unix timestamp functions."""

from datetime import datetime

import polars as pl
import pytest

from flowanalyzer.reference.configs import (
    AlignTimeConfig,
    ComputeUnixTimestampConfig,
    TimeWindowConfig,
)
from flowanalyzer.reference.core.aligntime import (
    align_time_dataframe,
    compute_unix_timestamp,
    detect_datetime_formats_from_column,
    get_time_windowed_data,
    rename_time_columns,
)
from flowanalyzer.reference.core.schema import TIME_COLUMN, UNIX_TIME_COLUMN

# ========== compute_unix_timestamp Tests ==========


def test_compute_unix_timestamp_basic():
    """Test basic Unix timestamp conversion with UTC timezone."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [
                datetime(2025, 1, 1, 0, 0, 0),
                datetime(2025, 1, 1, 1, 0, 0),
                datetime(2025, 1, 1, 2, 0, 0),
            ]
        }
    )

    result = compute_unix_timestamp(dataframe=df, source_tz="UTC", time_columns=[TIME_COLUMN])

    # Check that unix_timestamp column was added
    assert UNIX_TIME_COLUMN in result.columns

    # Verify Unix timestamp calculations
    # 2025-01-01 00:00:00 UTC = 1735689600
    expected_first = 1735689600
    assert result[UNIX_TIME_COLUMN][0] == expected_first


def test_compute_unix_timestamp_different_timezones():
    """Test Unix timestamp conversion with different source timezones."""
    # Same local time in different timezones should produce different Unix timestamps
    df = pl.DataFrame({TIME_COLUMN: [datetime(2025, 1, 1, 12, 0, 0)]})

    result_utc = compute_unix_timestamp(
        dataframe=df.clone(), source_tz="UTC", time_columns=[TIME_COLUMN]
    )
    result_chicago = compute_unix_timestamp(
        dataframe=df.clone(), source_tz="America/Chicago", time_columns=[TIME_COLUMN]
    )

    # Chicago is UTC-6 (or UTC-5 in DST), so same local time is different Unix timestamp
    # 12:00 UTC vs 12:00 Chicago (which is 18:00 UTC in winter)
    assert result_utc[UNIX_TIME_COLUMN][0] != result_chicago[UNIX_TIME_COLUMN][0]


def test_compute_unix_timestamp_string_input():
    """Test Unix timestamp conversion when time column contains strings."""
    df = pl.DataFrame({TIME_COLUMN: ["2025-01-01 00:00:00", "2025-01-01 01:00:00"]})

    result = compute_unix_timestamp(dataframe=df, source_tz="UTC", time_columns=[TIME_COLUMN])

    assert UNIX_TIME_COLUMN in result.columns
    assert len(result) == 2
    # Verify that conversion happened
    assert result[UNIX_TIME_COLUMN][0] > 0


def test_compute_unix_timestamp_missing_column():
    """Test that missing time column raises ValueError."""
    df = pl.DataFrame({"wrong_column": [datetime(2025, 1, 1)]})

    with pytest.raises(ValueError, match="Time column 'time' not found"):
        compute_unix_timestamp(dataframe=df, source_tz="UTC", time_columns=[TIME_COLUMN])


def test_compute_unix_timestamp_no_timezone():
    """Test that missing timezone raises ValueError."""
    df = pl.DataFrame({TIME_COLUMN: [datetime(2025, 1, 1)]})

    with pytest.raises(ValueError, match="Source timezone must be specified"):
        compute_unix_timestamp(dataframe=df, source_tz=None, time_columns=[TIME_COLUMN])


def test_compute_unix_timestamp_multiple_columns():
    """Test Unix timestamp conversion for multiple time columns."""
    df = pl.DataFrame(
        {
            "start_time": [datetime(2025, 1, 1, 0, 0, 0)],
            "stop_time": [datetime(2025, 1, 1, 1, 0, 0)],
        }
    )

    result = compute_unix_timestamp(
        dataframe=df, source_tz="UTC", time_columns=["start_time", "stop_time"]
    )

    # Should create unix_start_time and unix_stop_time columns
    assert "unix_start_time" in result.columns
    assert "unix_stop_time" in result.columns


def test_compute_unix_timestamp_drops_nulls():
    """Test that null timestamps are dropped."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [
                datetime(2025, 1, 1),
                None,
                datetime(2025, 1, 3),
            ]
        }
    )

    result = compute_unix_timestamp(dataframe=df, source_tz="UTC", time_columns=[TIME_COLUMN])

    # Should drop the null row
    assert len(result) == 2


# ========== get_time_windowed_data Tests ==========


def test_get_time_windowed_data_with_both_bounds():
    """Test filtering data with both start and end times."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [
                1735689600,  # 2025-01-01 00:00:00 UTC
                1735693200,  # 2025-01-01 01:00:00 UTC
                1735696800,  # 2025-01-01 02:00:00 UTC
                1735700400,  # 2025-01-01 03:00:00 UTC
            ]
        }
    )

    result = get_time_windowed_data(
        dataframe=df,
        start_time="2025-01-01 01:00:00",
        end_time="2025-01-01 02:00:00",
        start_time_column=UNIX_TIME_COLUMN,
        end_time_column=UNIX_TIME_COLUMN,
    )

    # Should keep only rows between 01:00 and 02:00
    assert len(result) == 2
    assert result[UNIX_TIME_COLUMN][0] == 1735693200
    assert result[UNIX_TIME_COLUMN][1] == 1735696800


def test_get_time_windowed_data_start_only():
    """Test filtering data with only start time."""
    df = pl.DataFrame({UNIX_TIME_COLUMN: [1735689600, 1735693200, 1735696800]})

    result = get_time_windowed_data(
        dataframe=df,
        start_time="2025-01-01 01:00:00",
        end_time=None,
        start_time_column=UNIX_TIME_COLUMN,
        end_time_column=UNIX_TIME_COLUMN,
    )

    # Should keep rows >= 01:00
    assert len(result) == 2


def test_get_time_windowed_data_end_only():
    """Test filtering data with only end time."""
    df = pl.DataFrame({UNIX_TIME_COLUMN: [1735689600, 1735693200, 1735696800]})

    result = get_time_windowed_data(
        dataframe=df,
        start_time=None,
        end_time="2025-01-01 01:00:00",
        start_time_column=UNIX_TIME_COLUMN,
        end_time_column=UNIX_TIME_COLUMN,
    )

    # Should keep rows <= 01:00
    assert len(result) == 2


def test_get_time_windowed_data_no_matches():
    """Test filtering when no data falls within window."""
    df = pl.DataFrame({UNIX_TIME_COLUMN: [1735689600, 1735693200]})

    result = get_time_windowed_data(
        dataframe=df,
        start_time="2025-01-01 10:00:00",
        end_time="2025-01-01 11:00:00",
        start_time_column=UNIX_TIME_COLUMN,
        end_time_column=UNIX_TIME_COLUMN,
    )

    # Should return empty DataFrame
    assert len(result) == 0


def test_get_time_windowed_data_all_matches():
    """Test filtering when all data falls within window."""
    df = pl.DataFrame({UNIX_TIME_COLUMN: [1735693200, 1735696800]})

    result = get_time_windowed_data(
        dataframe=df,
        start_time="2025-01-01 00:00:00",
        end_time="2025-01-01 23:59:59",
        start_time_column=UNIX_TIME_COLUMN,
        end_time_column=UNIX_TIME_COLUMN,
    )

    # Should keep all rows
    assert len(result) == 2


# ========== rename_time_columns Tests ==========


def test_rename_time_columns_basic():
    """Test basic column renaming."""
    df = pl.DataFrame(
        {
            "timestamp": [datetime(2025, 1, 1)],
            "unix_timestamp_col": [1735689600],
            "other_column": [100],
        }
    )

    result = rename_time_columns(dataframe=df, timestamp_column="timestamp")

    # Should rename timestamp to time
    assert TIME_COLUMN in result.columns
    assert "timestamp" not in result.columns


def test_rename_time_columns_with_unix():
    """Test renaming both datetime and Unix timestamp columns."""
    df = pl.DataFrame(
        {
            "my_time": [datetime(2025, 1, 1)],
            "unix_my_time": [1735689600],
        }
    )

    result = rename_time_columns(dataframe=df, timestamp_column="my_time")

    # Should rename both columns
    assert TIME_COLUMN in result.columns
    assert UNIX_TIME_COLUMN in result.columns
    assert "my_time" not in result.columns
    assert "unix_my_time" not in result.columns


def test_rename_time_columns_already_correct():
    """Test when column names are already correct."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1)],
            UNIX_TIME_COLUMN: [1735689600],
        }
    )

    result = rename_time_columns(dataframe=df, timestamp_column=TIME_COLUMN)

    # Should remain unchanged
    assert TIME_COLUMN in result.columns
    assert UNIX_TIME_COLUMN in result.columns
    assert len(result.columns) == 2


def test_rename_time_columns_missing_column():
    """Test when specified column doesn't exist."""
    df = pl.DataFrame({"other_column": [100]})

    result = rename_time_columns(dataframe=df, timestamp_column="missing_column")

    # Should return DataFrame unchanged
    assert "other_column" in result.columns
    assert len(result.columns) == 1


# ========== detect_datetime_formats_from_column Tests ==========


def test_detect_datetime_formats_iso():
    """Test detection of ISO format datetime strings."""
    df = pl.DataFrame(
        {
            "timestamp": [
                "2025-01-01 00:00:00",
                "2025-01-02 12:30:45",
                "2025-01-03 23:59:59",
            ]
        }
    )

    format_detected = detect_datetime_formats_from_column(df=df, column="timestamp")

    assert format_detected == "%Y-%m-%d %H:%M:%S"


def test_detect_datetime_formats_slash_separated():
    """Test detection of slash-separated datetime format."""
    df = pl.DataFrame({"timestamp": ["01/15/2025", "02/20/2025", "03/25/2025"]})

    format_detected = detect_datetime_formats_from_column(df=df, column="timestamp")

    assert format_detected == "%m/%d/%Y"


def test_detect_datetime_formats_with_nulls():
    """Test format detection when column contains nulls."""
    df = pl.DataFrame({"timestamp": ["2025-01-01", None, "2025-01-03", None]})

    format_detected = detect_datetime_formats_from_column(df=df, column="timestamp")

    # Should detect format ignoring nulls
    assert format_detected == "%Y-%m-%d"


def test_detect_datetime_formats_no_match():
    """Test that unrecognized format raises ValueError."""
    df = pl.DataFrame({"timestamp": ["not a date", "also not a date"]})

    with pytest.raises(ValueError, match="Could not detect a datetime format"):
        detect_datetime_formats_from_column(df=df, column="timestamp")


# ========== align_time_dataframe Tests ==========


def test_align_time_dataframe_with_unix_timestamp(temp_logger):
    """Test full alignment with Unix timestamp computation."""
    df = pl.DataFrame({TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)]})

    config = AlignTimeConfig(
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
        time_window=TimeWindowConfig(start_time="", stop_time=""),  # Empty strings = no filtering
    )

    result = align_time_dataframe(
        dataframe=df, align_time_config=config, time_columns=[TIME_COLUMN], logger=temp_logger
    )

    # Should have both time and unix_timestamp columns
    assert TIME_COLUMN in result.columns
    assert UNIX_TIME_COLUMN in result.columns


def test_align_time_dataframe_with_windowing(temp_logger):
    """Test full alignment with time windowing."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(24)],
        }
    )

    config = AlignTimeConfig(
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
        time_window=TimeWindowConfig(
            start_time="2025-01-01 06:00:00", stop_time="2025-01-01 18:00:00"
        ),
    )

    result = align_time_dataframe(
        dataframe=df, align_time_config=config, time_columns=[TIME_COLUMN], logger=temp_logger
    )

    # Should filter to 6am-6pm range (13 hours: 06:00 through 18:00)
    assert len(result) >= 10 and len(result) <= 14


def test_align_time_dataframe_no_windowing(temp_logger):
    """Test alignment with only Unix timestamp, no windowing."""
    df = pl.DataFrame({TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)]})

    config = AlignTimeConfig(
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
        time_window=TimeWindowConfig(start_time="", stop_time=""),  # Empty = no filtering
    )

    result = align_time_dataframe(
        dataframe=df, align_time_config=config, time_columns=[TIME_COLUMN], logger=temp_logger
    )

    # Should preserve all rows
    assert len(result) == 5


def test_align_time_dataframe_minimal_config(temp_logger):
    """Test alignment with minimal valid config."""
    df = pl.DataFrame({TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)]})

    config = AlignTimeConfig(
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
        time_window=TimeWindowConfig(start_time="", stop_time=""),
    )

    result = align_time_dataframe(
        dataframe=df, align_time_config=config, time_columns=[TIME_COLUMN], logger=temp_logger
    )

    # Should complete without error
    assert len(result) == 5


def test_align_time_dataframe_multiple_time_columns(temp_logger):
    """Test alignment with multiple time columns (e.g., start and stop)."""
    df = pl.DataFrame(
        {
            "start_time": [datetime(2025, 1, 1, i) for i in range(3)],
            "stop_time": [datetime(2025, 1, 1, i + 1) for i in range(3)],
        }
    )

    config = AlignTimeConfig(
        compute_unix_timestamp=ComputeUnixTimestampConfig(timezone="UTC"),
        time_window=TimeWindowConfig(start_time="", stop_time=""),
    )

    result = align_time_dataframe(
        dataframe=df,
        align_time_config=config,
        time_columns=["start_time", "stop_time"],
        logger=temp_logger,
    )

    # Should have Unix timestamps for both columns
    assert "unix_start_time" in result.columns
    assert "unix_stop_time" in result.columns


@pytest.mark.parametrize(
    "timezone",
    ["UTC", "America/Chicago", "Europe/Berlin", "America/New_York", "Asia/Tokyo"],
)
def test_compute_unix_timestamp_parametrized_timezones(timezone: str):
    """Test Unix timestamp conversion for various timezones."""
    df = pl.DataFrame(
        {TIME_COLUMN: [datetime(2025, 6, 15, 12, 0, 0)]}
    )  # Mid-year to avoid DST issues

    result = compute_unix_timestamp(dataframe=df, source_tz=timezone, time_columns=[TIME_COLUMN])

    # Should successfully convert regardless of timezone
    assert UNIX_TIME_COLUMN in result.columns
    assert len(result) == 1
    assert result[UNIX_TIME_COLUMN][0] > 0
