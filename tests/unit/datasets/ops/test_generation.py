"""Unit tests for dataset generation ops."""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from dagster import build_op_context
from flowanalyzer.datasets.configs import BatchDatasetConfig, TestReferenceConfig
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata
from flowanalyzer.datasets.ops.get_normalization_params import (
    compute_normalization_parameters_op,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_dataset_op
from flowanalyzer.datasets.ops.reference import load_test_references_op
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams
from flowanalyzer.utils.filenames import Dirnames


@pytest.fixture
def mock_dataset_pipeline_config():
    """Mock dataset pipeline config."""
    config = MagicMock()
    config.get_cleaning_config.return_value = MagicMock(
        interpolate=True, interpolation_type="nearest"
    )
    config.get_sampling_config.return_value = MagicMock(
        ascan_start=5, ascan_stop=108, a_scan_stride=4, num_of_partitions=2
    )
    config.get_load_measurements_config.return_value = MagicMock(
        measurements_to_load=["04F_04F_00"]
    )
    config.get_dataset_name.return_value = "test_dataset"
    config.get_temperature_data_config.return_value = MagicMock(enable_temperature_correction=False)
    config.batch_size = 10
    config.sampling_fraction = 0.1
    config.normalization_metric = "max"
    return config


def test_compute_normalization_parameters_op_structure():
    """Test that compute_normalization_parameters_op has correct structure."""
    assert hasattr(compute_normalization_parameters_op, "required_resource_keys")
    assert "dataset_pipeline_config" in compute_normalization_parameters_op.required_resource_keys


def test_preprocess_dataset_op_structure():
    """Test that preprocess_dataset_op has correct structure."""
    assert hasattr(preprocess_dataset_op, "required_resource_keys")
    assert "dataset_storage" in preprocess_dataset_op.required_resource_keys
    assert "dataset_pipeline_config" in preprocess_dataset_op.required_resource_keys


def test_preprocess_dataset_op_validates_sub_folder(
    tmp_output_storage, mock_dataset_pipeline_config
):
    """Test that preprocess_dataset_op validates sub_folder configuration."""
    invalid_config = BatchDatasetConfig(sub_folder="invalid_folder")
    context = build_op_context(
        resources={
            "dataset_storage": tmp_output_storage,
            "dataset_pipeline_config": mock_dataset_pipeline_config,
        },
    )

    with pytest.raises(ValueError, match="sub_folder must be one of"):
        preprocess_dataset_op(
            context,
            sensor_files=[],
            dataset_normalization_parameters=BscanNormalizationParams(metric="max"),
            config=invalid_config,
        )


def test_load_test_references_op_structure():
    """Test that load_test_references_op has correct structure."""
    assert hasattr(load_test_references_op, "required_resource_keys")
    assert "reference_output_storage" in load_test_references_op.required_resource_keys
    assert "dataset_storage" in load_test_references_op.required_resource_keys


def test_load_test_references_op_skips_non_test_dataset(tmp_output_storage):
    """Test that load_test_references_op skips non-test datasets."""
    metadata = DatasetMetadata(
        name="test_dataset",
        config={},
        sub_dir=Dirnames.train_dataset,
        logged_bscans=pd.DataFrame({"timestamp": [1234567890]}),
    )
    config = TestReferenceConfig()
    context = build_op_context(
        resources={
            "reference_output_storage": tmp_output_storage,
            "dataset_storage": tmp_output_storage,
        },
    )

    result = load_test_references_op(context, metadata, config)

    assert result is None


def test_load_test_references_op_empty_dataframe(tmp_output_storage):
    """Test that load_test_references_op handles empty DataFrame gracefully."""
    metadata = DatasetMetadata(
        name="test_dataset",
        config={},
        sub_dir=Dirnames.test_dataset,
        logged_bscans=pd.DataFrame(),
    )
    config = TestReferenceConfig()
    context = build_op_context(
        resources={
            "reference_output_storage": tmp_output_storage,
            "dataset_storage": tmp_output_storage,
        },
    )

    result = load_test_references_op(context, metadata, config)

    assert result is None


def test_compute_normalization_parameters_op_empty_sensor_files(mock_dataset_pipeline_config):
    """Test that compute_normalization_parameters_op raises ValueError for empty list."""
    context = build_op_context(
        resources={"dataset_pipeline_config": mock_dataset_pipeline_config},
    )

    with pytest.raises(ValueError, match="sensor_files list is empty"):
        compute_normalization_parameters_op(context, sensor_files=[])


def test_preprocess_dataset_op_empty_sensor_files(tmp_output_storage, mock_dataset_pipeline_config):
    """Test that preprocess_dataset_op raises ValueError for empty sensor files list."""
    config = BatchDatasetConfig(sub_folder=Dirnames.train_dataset)
    context = build_op_context(
        resources={
            "dataset_storage": tmp_output_storage,
            "dataset_pipeline_config": mock_dataset_pipeline_config,
        },
    )

    with pytest.raises(ValueError, match="sensor_files list is empty"):
        preprocess_dataset_op(
            context,
            sensor_files=[],
            dataset_normalization_parameters=BscanNormalizationParams(metric="max"),
            config=config,
        )
