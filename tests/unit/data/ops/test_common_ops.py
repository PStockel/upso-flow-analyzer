"""Unit tests for common ops in data module."""

from unittest.mock import MagicMock

import pytest

from dagster import build_op_context
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage


def test_collect_sensor_files_op_success(tmp_path):
    """Test collect_sensor_files_op with valid configuration."""
    storage = LocalDataStorage(base_path=str(tmp_path))

    test_files = [
        tmp_path / "sensor_20250822_120000_001.hdf5",
        tmp_path / "sensor_20250822_130000_001.hdf5",
        tmp_path / "sensor_20250822_140000_001.hdf5",
    ]
    for file in test_files:
        file.write_bytes(b"mock data")

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="sensor",
        file_extension=".hdf5",
    )

    context = build_op_context(
        resources={
            "emat_input_storage": storage,
            "set_configuration": False,
        },
    )

    result = collect_sensor_files_op(context, config)

    assert isinstance(result, list)
    assert len(result) == 3
    assert all(isinstance(file, EmatSensorDataFile) for file in result)


def test_collect_sensor_files_op_with_filter(tmp_path):
    """Test collect_sensor_files_op with filter string."""
    storage = LocalDataStorage(base_path=str(tmp_path))

    test_files = [
        tmp_path / "mux_config_20250822_120000_001.hdf5",
        tmp_path / "mux_config_20250822_130000_001.hdf5",
        tmp_path / "other_config_20250822_140000_001.hdf5",
    ]
    for file in test_files:
        file.write_bytes(b"mock data")

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    context = build_op_context(
        resources={
            "emat_input_storage": storage,
            "set_configuration": False,
        },
    )

    result = collect_sensor_files_op(context, config)

    assert len(result) == 2
    assert all("mux_config" in file.filename for file in result)


def test_collect_sensor_files_op_no_files_found(tmp_path):
    """Test collect_sensor_files_op when no files match criteria."""
    storage = LocalDataStorage(base_path=str(tmp_path))

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="nonexistent",
        file_extension=".hdf5",
    )

    context = build_op_context(
        resources={
            "emat_input_storage": storage,
            "set_configuration": False,
        },
    )

    with pytest.raises(FileNotFoundError):
        collect_sensor_files_op(context, config)


def test_collect_sensor_files_op_logs_info(tmp_path):
    """Test that collect_sensor_files_op logs appropriate messages."""
    storage = LocalDataStorage(base_path=str(tmp_path))

    test_file = tmp_path / "sensor_20250822_120000_001.hdf5"
    test_file.write_bytes(b"mock data")

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="sensor",
        file_extension=".hdf5",
    )

    mock_logger = MagicMock()
    context = build_op_context(
        resources={
            "emat_input_storage": storage,
            "set_configuration": False,
        },
    )
    context._log = mock_logger

    collect_sensor_files_op(context, config)

    assert mock_logger.info.call_count >= 2


def test_collect_sensor_files_op_config_mode(tmp_path):
    """Test collect_sensor_files_op returns empty list in configuration mode."""
    storage = LocalDataStorage(base_path=str(tmp_path))

    # Create some test files that would normally be collected
    test_file = tmp_path / "sensor_20250822_120000_001.hdf5"
    test_file.write_bytes(b"mock data")

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="sensor",
        file_extension=".hdf5",
    )

    # Create context with set_configuration=True
    context = build_op_context(
        resources={
            "emat_input_storage": storage,
            "set_configuration": True,
        },
    )

    result = collect_sensor_files_op(context, config)

    # Should return empty list in configuration mode
    assert result == []
