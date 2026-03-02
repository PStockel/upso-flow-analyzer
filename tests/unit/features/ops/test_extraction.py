"""Unit tests for datahandler feature extraction ops."""

from dagster import build_op_context
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.features.config import DataHandlerConfig
from flowanalyzer.features.ops.extraction import extract_datahandler_features_op


def test_extract_datahandler_features_op_skips_in_config_mode(tmp_path):
    """Test that feature extraction is skipped in configuration mode."""
    # Arrange
    storage = LocalDataStorage(base_path=str(tmp_path))
    config = DataHandlerConfig(config_id="test-config-id")

    context = build_op_context(
        resources={
            "output_storage": storage,
            "set_configuration": True,
        },
    )

    # Act - should skip processing and return None
    result = extract_datahandler_features_op(context, sensor_files=[], config=config)

    # Assert
    assert result is None


def test_extract_datahandler_features_op_handles_empty_sensor_files(tmp_path):
    """Test that feature extraction handles empty sensor file list gracefully."""
    # Arrange
    storage = LocalDataStorage(base_path=str(tmp_path))
    config = DataHandlerConfig(config_id="test-config-id")

    context = build_op_context(
        resources={
            "output_storage": storage,
            "set_configuration": False,
        },
    )

    # Act - should handle empty list without error
    result = extract_datahandler_features_op(context, sensor_files=[], config=config)

    # Assert - no output files should be created
    assert result is None
    assert list(tmp_path.iterdir()) == []
