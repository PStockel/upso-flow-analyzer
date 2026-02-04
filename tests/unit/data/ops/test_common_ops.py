"""Unit tests for common ops."""

from unittest.mock import MagicMock, patch

import pytest

from dagster import build_op_context
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.data.sensor.file import EmatSensorDataFile


@patch("flowanalyzer.data.ops.common_ops.collect_sensor_files")
def test_collect_sensor_files_op_success(mock_collect_sensor_files):
    """Test successful collection of sensor files."""
    # Arrange
    mock_storage = MagicMock()
    mock_storage.base_path = "/mock/path"

    mock_sensor_file = MagicMock(spec=EmatSensorDataFile)
    mock_sensor_file.unix_timestamp = 1234567890
    mock_collect_sensor_files.return_value = [mock_sensor_file]

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    context = build_op_context(
        resources={"emat_input_storage": mock_storage},
    )

    # Act
    result = collect_sensor_files_op(context, config)

    # Assert
    assert len(result) == 1
    assert result[0] == mock_sensor_file
    mock_collect_sensor_files.assert_called_once_with(
        data_storage=mock_storage,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=context.log,
    )


@patch("flowanalyzer.data.ops.common_ops.collect_sensor_files")
def test_collect_sensor_files_op_empty_result(mock_collect_sensor_files):
    """Test collection when no files are found raises error."""
    # Arrange
    mock_storage = MagicMock()
    mock_storage.base_path = "/mock/path"

    mock_collect_sensor_files.side_effect = FileNotFoundError("No files found")

    config = EmatSensorFilesConfig(
        start_time="2025-08-22 00:00:00",
        stop_time="2025-08-23 00:00:00",
        filter_string="nonexistent",
        file_extension=".hdf5",
    )

    context = build_op_context(
        resources={"emat_input_storage": mock_storage},
    )

    # Act & Assert
    with pytest.raises(FileNotFoundError):
        collect_sensor_files_op(context, config)
