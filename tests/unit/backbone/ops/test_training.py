"""Unit tests for backbone training ops."""

from unittest.mock import MagicMock, patch

import pytest

from dagster import build_op_context
from flowanalyzer.backbone.configs import EvaluateModelConfig, TrainModelConfig
from flowanalyzer.backbone.ops.training import (
    evaluate_backbone_model_op,
    get_test_files_op,
    get_train_files_op,
    get_validation_files_op,
    load_datasets_metadata_op,
    log_backbone_model_op,
    train_backbone_model_op,
)
from flowanalyzer.datasets.configs import LoadDatasetConfig
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata
from flowanalyzer.utils.filenames import Dirnames


@pytest.fixture
def mock_dataset_metadata():
    """Create mock dataset metadata."""
    return DatasetMetadata(
        name="test_dataset",
        config={
            "filter_str": "test",
            "file_extension": ".hdf5",
            "measurements_to_load": ["04F_04F_00"],
        },
        sub_dir=Dirnames.train_dataset,
    )


@pytest.fixture
def mock_train_config():
    """Create mock training configuration."""
    return TrainModelConfig(
        epochs=2,
        learning_rate=0.001,
        batch_size=4,
        model_name="bb-ematresnet",
        train_sampling=0.1,
        val_sampling=0.1,
    )


@pytest.fixture
def mock_eval_config():
    """Create mock evaluation configuration."""
    return EvaluateModelConfig(test_sampling=0.1)


def test_load_datasets_metadata_op_structure():
    """Test that load_datasets_metadata_op has correct structure."""
    assert hasattr(load_datasets_metadata_op, "required_resource_keys")
    assert "dataset_storage" in load_datasets_metadata_op.required_resource_keys
    # Check it has multiple outputs
    assert hasattr(load_datasets_metadata_op, "output_dict")
    assert len(load_datasets_metadata_op.output_dict) == 3
    assert "train_metadata" in load_datasets_metadata_op.output_dict
    assert "test_metadata" in load_datasets_metadata_op.output_dict
    assert "val_metadata" in load_datasets_metadata_op.output_dict


def test_get_train_files_op_structure():
    """Test that get_train_files_op has correct structure."""
    assert hasattr(get_train_files_op, "required_resource_keys")
    assert "dataset_storage" in get_train_files_op.required_resource_keys


def test_get_validation_files_op_structure():
    """Test that get_validation_files_op has correct structure."""
    assert hasattr(get_validation_files_op, "required_resource_keys")
    assert "dataset_storage" in get_validation_files_op.required_resource_keys


def test_get_test_files_op_structure():
    """Test that get_test_files_op has correct structure."""
    assert hasattr(get_test_files_op, "required_resource_keys")
    assert "dataset_storage" in get_test_files_op.required_resource_keys


def test_train_backbone_model_op_structure():
    """Test that train_backbone_model_op has correct structure."""
    assert hasattr(train_backbone_model_op, "required_resource_keys")
    assert "mlflow_resource" in train_backbone_model_op.required_resource_keys


def test_evaluate_backbone_model_op_structure():
    """Test that evaluate_backbone_model_op has correct structure."""
    assert hasattr(evaluate_backbone_model_op, "required_resource_keys")
    assert "dataset_storage" in evaluate_backbone_model_op.required_resource_keys


def test_log_backbone_model_op_structure():
    """Test that log_backbone_model_op has correct structure."""
    assert hasattr(log_backbone_model_op, "required_resource_keys")
    assert "mlflow_resource" in log_backbone_model_op.required_resource_keys
