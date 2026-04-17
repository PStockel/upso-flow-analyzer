"""Unit tests for dataset generation ops.

Note: Structure-only tests (checking hasattr/resource_keys) were removed as they
don't test actual behavior. This file now contains only behavioral tests.
"""

from unittest.mock import MagicMock

import polars as pl
import pytest

from dagster import build_op_context
from flowanalyzer.datasets.configs import BatchDatasetConfig, TestReferenceConfig
from flowanalyzer.datasets.core.datasetmetadata import DatasetMetadata
from flowanalyzer.datasets.ops.normalization import (
    compute_normalization_parameters_op,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_dataset_op
from flowanalyzer.datasets.ops.reference import load_test_references_op
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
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


def test_load_test_references_op_skips_non_test_dataset(tmp_output_storage):
    """Test that load_test_references_op skips non-test datasets."""
    metadata = DatasetMetadata(
        name="test_dataset",
        config={},
        sub_dir=Dirnames.train_dataset,
        logged_bscans=pl.DataFrame({"timestamp": [1234567890]}),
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
        logged_bscans=pl.DataFrame(),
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
