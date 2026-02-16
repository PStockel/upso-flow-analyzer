"""Unit tests for automation utility functions."""

import datetime
import logging
from unittest.mock import MagicMock, patch

import pytest

from flowanalyzer.automation.utils import (
    extract_timestamp_from_filename,
    get_input_file_timestamps,
    get_oldest_unprocessed_period,
)


def test_extract_timestamp_from_filename_valid():
    """Test extracting timestamp from valid filename formats."""
    # Standard format: *_YYYYMMDD_hhmmss_xxx.hdf5
    filename = "sensor_data_20250115_143000_001.hdf5"
    result = extract_timestamp_from_filename(filename)

    assert result is not None
    assert result.year == 2025
    assert result.month == 1
    assert result.day == 15
    assert result.hour == 14
    assert result.minute == 30
    assert result.second == 0
    assert result.tzinfo == datetime.UTC


def test_extract_timestamp_from_filename_various_formats():
    """Test extracting timestamp from various valid filename formats."""
    test_cases = [
        (
            "prefix_20250101_000000_999.hdf5",
            datetime.datetime(2025, 1, 1, 0, 0, 0, tzinfo=datetime.UTC),
        ),
        (
            "data_20231231_235959_123.hdf5",
            datetime.datetime(2023, 12, 31, 23, 59, 59, tzinfo=datetime.UTC),
        ),
        (
            "long_prefix_name_20240615_120000_456.hdf5",
            datetime.datetime(2024, 6, 15, 12, 0, 0, tzinfo=datetime.UTC),
        ),
    ]

    for filename, expected_dt in test_cases:
        result = extract_timestamp_from_filename(filename)
        assert result == expected_dt, f"Failed for {filename}"


def test_extract_timestamp_from_filename_invalid():
    """Test extracting timestamp from malformed filenames returns None."""
    logger = MagicMock(spec=logging.Logger)

    invalid_filenames = [
        "invalid_format.hdf5",  # No date/time
        "sensor_20250115.hdf5",  # Missing time
        "sensor_2025-01-15_14-30-00_001.hdf5",  # Wrong format (dashes)
        "sensor_20250115_14_001.hdf5",  # Missing seconds
        "sensor.hdf5",  # No timestamp at all
        "",  # Empty string
    ]

    for filename in invalid_filenames:
        result = extract_timestamp_from_filename(filename, logger=logger)
        assert result is None, f"Should return None for {filename}"

    # Verify warnings were logged
    assert logger.warning.call_count == len(invalid_filenames)


def test_extract_timestamp_from_filename_no_logger():
    """Test extracting timestamp without logger doesn't crash on invalid input."""
    result = extract_timestamp_from_filename("invalid.hdf5")
    assert result is None


def test_get_input_file_timestamps_success(tmp_path):
    """Test getting input file timestamps from storage."""
    # Mock DataStorage
    mock_storage = MagicMock()
    mock_storage.base_path = str(tmp_path)

    # Mock file list with various timestamps
    mock_files = [
        "data/sensor_20250115_100000_001.hdf5",
        "data/sensor_20250115_110000_002.hdf5",
        "data/sensor_20250115_120000_003.hdf5",
        "data/sensor_20250115_130000_004.hdf5",
    ]
    mock_storage.ls.return_value = mock_files

    start_time = datetime.datetime(2025, 1, 15, 10, 0, 0, tzinfo=datetime.UTC)
    stop_time = datetime.datetime(2025, 1, 15, 13, 0, 0, tzinfo=datetime.UTC)
    logger = MagicMock(spec=logging.Logger)

    result = get_input_file_timestamps(
        storage=mock_storage,
        start_time=start_time,
        stop_time=stop_time,
        filter_str="sensor",
        file_extension=".hdf5",
        logger=logger,
    )

    # Should return 3 timestamps (10:00, 11:00, 12:00) - 13:00 is excluded (< stop_time)
    assert len(result) == 3
    assert result[0] == datetime.datetime(2025, 1, 15, 10, 0, 0, tzinfo=datetime.UTC)
    assert result[1] == datetime.datetime(2025, 1, 15, 11, 0, 0, tzinfo=datetime.UTC)
    assert result[2] == datetime.datetime(2025, 1, 15, 12, 0, 0, tzinfo=datetime.UTC)

    # Verify timestamps are sorted
    assert result == sorted(result)


def test_get_input_file_timestamps_filter():
    """Test filtering files by extension and filter string."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/data"

    mock_files = [
        "sensor_A_20250115_100000_001.hdf5",
        "sensor_B_20250115_110000_002.hdf5",
        "sensor_A_20250115_120000_003.hdf5",
        "other_20250115_130000_004.txt",  # Wrong extension
    ]
    mock_storage.ls.return_value = mock_files

    start_time = datetime.datetime(2025, 1, 15, 0, 0, 0, tzinfo=datetime.UTC)
    stop_time = datetime.datetime(2025, 1, 15, 23, 59, 59, tzinfo=datetime.UTC)
    logger = MagicMock(spec=logging.Logger)

    # Filter for sensor_A only
    result = get_input_file_timestamps(
        storage=mock_storage,
        start_time=start_time,
        stop_time=stop_time,
        filter_str="sensor_A",
        file_extension=".hdf5",
        logger=logger,
    )

    # Should only get sensor_A files
    assert len(result) == 2
    assert result[0] == datetime.datetime(2025, 1, 15, 10, 0, 0, tzinfo=datetime.UTC)
    assert result[1] == datetime.datetime(2025, 1, 15, 12, 0, 0, tzinfo=datetime.UTC)


def test_get_input_file_timestamps_no_files():
    """Test error when no files match criteria."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/data"
    mock_storage.ls.return_value = []

    start_time = datetime.datetime(2025, 1, 15, 0, 0, 0, tzinfo=datetime.UTC)
    stop_time = datetime.datetime(2025, 1, 15, 23, 59, 59, tzinfo=datetime.UTC)
    logger = MagicMock(spec=logging.Logger)

    with pytest.raises(FileNotFoundError) as exc_info:
        get_input_file_timestamps(
            storage=mock_storage,
            start_time=start_time,
            stop_time=stop_time,
            filter_str="sensor",
            file_extension=".hdf5",
            logger=logger,
        )

    assert "No sensor files found" in str(exc_info.value)
    assert logger.error.called


def test_get_input_file_timestamps_no_files_in_range():
    """Test error when files exist but none in time range."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/data"

    # Files outside the requested time range
    mock_files = [
        "sensor_20250114_100000_001.hdf5",  # Day before
        "sensor_20250116_100000_002.hdf5",  # Day after
    ]
    mock_storage.ls.return_value = mock_files

    start_time = datetime.datetime(2025, 1, 15, 0, 0, 0, tzinfo=datetime.UTC)
    stop_time = datetime.datetime(2025, 1, 15, 23, 59, 59, tzinfo=datetime.UTC)
    logger = MagicMock(spec=logging.Logger)

    with pytest.raises(FileNotFoundError) as exc_info:
        get_input_file_timestamps(
            storage=mock_storage,
            start_time=start_time,
            stop_time=stop_time,
            filter_str="sensor",
            file_extension=".hdf5",
            logger=logger,
        )

    assert "between" in str(exc_info.value)
    assert logger.error.called


def test_get_input_file_timestamps_handles_malformed():
    """Test that malformed filenames are skipped gracefully."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/data"

    mock_files = [
        "sensor_20250115_100000_001.hdf5",  # Valid
        "sensor_invalid_format.hdf5",  # Malformed but matches filter - should be skipped
        "sensor_20250115_110000_002.hdf5",  # Valid
    ]
    mock_storage.ls.return_value = mock_files

    start_time = datetime.datetime(2025, 1, 15, 0, 0, 0, tzinfo=datetime.UTC)
    stop_time = datetime.datetime(2025, 1, 15, 23, 59, 59, tzinfo=datetime.UTC)
    logger = MagicMock(spec=logging.Logger)

    result = get_input_file_timestamps(
        storage=mock_storage,
        start_time=start_time,
        stop_time=stop_time,
        filter_str="sensor",
        file_extension=".hdf5",
        logger=logger,
    )

    # Should only get valid timestamps
    assert len(result) == 2
    # Warning should have been logged for malformed file
    assert logger.warning.called


def test_get_oldest_unprocessed_timedelta_with_timestamps():
    """Test finding oldest unprocessed timedelta with timestamp list."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/output"
    logger = MagicMock(spec=logging.Logger)

    # Input timestamps
    input_timestamps = [
        datetime.datetime(2025, 1, 15, 10, 15, 30, tzinfo=datetime.UTC),
        datetime.datetime(2025, 1, 15, 10, 45, 10, tzinfo=datetime.UTC),
        datetime.datetime(2025, 1, 15, 11, 5, 20, tzinfo=datetime.UTC),
        datetime.datetime(2025, 1, 15, 12, 30, 40, tzinfo=datetime.UTC),
    ]

    # Mock processed timestamps - hour 10:00 already processed
    processed_timestamps = [
        datetime.datetime(2025, 1, 15, 10, 15, 30, tzinfo=datetime.UTC),
        datetime.datetime(2025, 1, 15, 10, 45, 10, tzinfo=datetime.UTC),
    ]

    with patch("flowanalyzer.automation.utils.get_processed_timestamps") as mock_get_processed:
        mock_get_processed.return_value = processed_timestamps

        start_time, stop_time = get_oldest_unprocessed_period(
            input_timestamps=input_timestamps,
            output_storage=mock_storage,
            job_name="test_job",
            logger=logger,
        )

    # Should return hour 11:00 (oldest unprocessed)
    assert start_time == datetime.datetime(2025, 1, 15, 11, 0, 0, tzinfo=datetime.UTC)
    assert stop_time == datetime.datetime(2025, 1, 15, 12, 0, 0, tzinfo=datetime.UTC)


def test_get_oldest_unprocessed_timedelta_guarantees_oldest():
    """Test that the function returns the OLDEST unprocessed timedelta."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/output"
    logger = MagicMock(spec=logging.Logger)

    # Input timestamps - multiple unprocessed timedelta
    input_timestamps = [
        datetime.datetime(2025, 1, 15, 14, 15, 30, tzinfo=datetime.UTC),  # Hour 14
        datetime.datetime(2025, 1, 15, 10, 45, 10, tzinfo=datetime.UTC),  # Hour 10 (oldest)
        datetime.datetime(2025, 1, 15, 12, 5, 20, tzinfo=datetime.UTC),  # Hour 12
        datetime.datetime(2025, 1, 15, 16, 30, 40, tzinfo=datetime.UTC),  # Hour 16
    ]

    # Nothing processed yet
    with patch("flowanalyzer.automation.utils.get_processed_timestamps") as mock_get_processed:
        mock_get_processed.return_value = []

        start_time, stop_time = get_oldest_unprocessed_period(
            input_timestamps=input_timestamps,
            output_storage=mock_storage,
            job_name="test_job",
            logger=logger,
        )

    # Should return hour 10:00 (the oldest) even though it's not first in the list
    assert start_time == datetime.datetime(2025, 1, 15, 10, 0, 0, tzinfo=datetime.UTC)
    assert stop_time == datetime.datetime(2025, 1, 15, 11, 0, 0, tzinfo=datetime.UTC)


def test_get_oldest_unprocessed_timedelta_all_processed():
    """Test when all timestamps have been processed."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/output"
    logger = MagicMock(spec=logging.Logger)

    input_timestamps = [
        datetime.datetime(2025, 1, 15, 10, 15, 30, tzinfo=datetime.UTC),
        datetime.datetime(2025, 1, 15, 10, 45, 10, tzinfo=datetime.UTC),
    ]

    # All timestamps already processed
    processed_timestamps = input_timestamps.copy()

    with patch("flowanalyzer.automation.utils.get_processed_timestamps") as mock_get_processed:
        mock_get_processed.return_value = processed_timestamps

        start_time, stop_time = get_oldest_unprocessed_period(
            input_timestamps=input_timestamps,
            output_storage=mock_storage,
            job_name="test_job",
            logger=logger,
        )

    # Should return None, None
    assert start_time is None
    assert stop_time is None


def test_get_oldest_unprocessed_timedelta_empty_input():
    """Test with empty input timestamp list."""
    mock_storage = MagicMock()
    mock_storage.base_path = "/output"
    logger = MagicMock(spec=logging.Logger)

    with patch("flowanalyzer.automation.utils.get_processed_timestamps") as mock_get_processed:
        mock_get_processed.return_value = []

        start_time, stop_time = get_oldest_unprocessed_period(
            input_timestamps=[],
            output_storage=mock_storage,
            job_name="test_job",
            logger=logger,
        )

    # Should return None, None
    assert start_time is None
    assert stop_time is None
