"""Unit tests for backbone training ops."""

from unittest.mock import MagicMock, Mock, patch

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


@patch("flowanalyzer.backbone.ops.training.load_dataset_metadata")
def test_load_datasets_metadata_op(mock_load_metadata, mock_dataset_metadata):
    """Test that load_datasets_metadata_op loads all three dataset splits."""
    mock_storage = MagicMock()
    context = build_op_context(
        resources={"dataset_storage": mock_storage},
    )
    config = LoadDatasetConfig(name="test_dataset")

    mock_load_metadata.return_value = mock_dataset_metadata

    train_metadata, test_metadata, val_metadata = load_datasets_metadata_op(context, config)

    assert mock_load_metadata.call_count == 3
    assert train_metadata == mock_dataset_metadata
    assert test_metadata == mock_dataset_metadata
    assert val_metadata == mock_dataset_metadata


@patch("flowanalyzer.backbone.ops.training.collect_all_sensor_files")
def test_get_train_files_op(mock_collect_files, mock_dataset_metadata):
    """Test that get_train_files_op collects sensor files correctly."""
    mock_storage = MagicMock()
    context = build_op_context(
        resources={"dataset_storage": mock_storage},
    )

    mock_files = [MagicMock(), MagicMock()]
    mock_collect_files.return_value = mock_files

    result = get_train_files_op(context, mock_dataset_metadata)

    assert result == mock_files
    assert mock_collect_files.called


@patch("flowanalyzer.backbone.ops.training.collect_all_sensor_files")
def test_get_validation_files_op(mock_collect_files, mock_dataset_metadata):
    """Test that get_validation_files_op collects sensor files correctly."""
    mock_storage = MagicMock()
    context = build_op_context(
        resources={"dataset_storage": mock_storage},
    )

    mock_files = [MagicMock(), MagicMock()]
    mock_collect_files.return_value = mock_files

    result = get_validation_files_op(context, mock_dataset_metadata)

    assert result == mock_files
    assert mock_collect_files.called


@patch("flowanalyzer.backbone.ops.training.collect_all_sensor_files")
def test_get_test_files_op(mock_collect_files, mock_dataset_metadata):
    """Test that get_test_files_op collects sensor files correctly."""
    mock_storage = MagicMock()
    context = build_op_context(
        resources={"dataset_storage": mock_storage},
    )

    mock_files = [MagicMock(), MagicMock()]
    mock_collect_files.return_value = mock_files

    result = get_test_files_op(context, mock_dataset_metadata)

    assert result == mock_files
    assert mock_collect_files.called


def test_train_backbone_model_op_validates_empty_train_files(
    mock_dataset_metadata, mock_train_config
):
    """Test that train_backbone_model_op validates empty train_files."""
    mock_mlflow_resource = MagicMock()
    context = build_op_context(
        resources={"mlflow_resource": mock_mlflow_resource},
    )

    with pytest.raises(ValueError, match="Cannot train model: train_files list is empty"):
        train_backbone_model_op(
            context,
            train_files=[],
            train_metadata=mock_dataset_metadata,
            val_files=[MagicMock()],
            val_metadata=mock_dataset_metadata,
            config=mock_train_config,
        )


def test_train_backbone_model_op_validates_empty_val_files(
    mock_dataset_metadata, mock_train_config
):
    """Test that train_backbone_model_op validates empty val_files."""
    mock_mlflow_resource = MagicMock()
    context = build_op_context(
        resources={"mlflow_resource": mock_mlflow_resource},
    )

    with pytest.raises(ValueError, match="Cannot train model: val_files list is empty"):
        train_backbone_model_op(
            context,
            train_files=[MagicMock()],
            train_metadata=mock_dataset_metadata,
            val_files=[],
            val_metadata=mock_dataset_metadata,
            config=mock_train_config,
        )


def test_evaluate_backbone_model_op_validates_empty_test_files(
    mock_dataset_metadata, mock_eval_config
):
    """Test that evaluate_backbone_model_op validates empty test_files."""
    mock_storage = MagicMock()
    mock_model = MagicMock()
    context = build_op_context(
        resources={"dataset_storage": mock_storage},
    )

    with pytest.raises(ValueError, match="Cannot evaluate model: test_files list is empty"):
        evaluate_backbone_model_op(
            context,
            test_files=[],
            test_metadata=mock_dataset_metadata,
            trained_model=mock_model,
            config=mock_eval_config,
        )


@patch("flowanalyzer.backbone.ops.training.log_abstract_model")
@patch("flowanalyzer.backbone.ops.training.save_config_to_run")
@patch("flowanalyzer.backbone.ops.training.set_model_name_tag")
@patch("flowanalyzer.backbone.ops.training.add_description_to_run")
@patch("flowanalyzer.backbone.ops.training.log_dagster_run_config")
def test_log_backbone_model_op(
    mock_log_dagster_config,
    mock_add_description,
    mock_set_name_tag,
    mock_save_config,
    mock_log_model,
    mock_dataset_metadata,
):
    """Test that log_backbone_model_op logs model correctly to MLflow."""
    mock_mlflow_resource = MagicMock()
    mock_mlflow_resource.mlflow_run_id = "test_run_id"
    mock_model = MagicMock()

    context = build_op_context(
        resources={"mlflow_resource": mock_mlflow_resource},
    )

    result = log_backbone_model_op(context, mock_model, mock_dataset_metadata)

    assert result == "test_run_id"
    assert mock_save_config.call_count == 2
    assert mock_log_model.called
    assert mock_set_name_tag.called
    assert mock_add_description.called
    assert mock_log_dagster_config.called
