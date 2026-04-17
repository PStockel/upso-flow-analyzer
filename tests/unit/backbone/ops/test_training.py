"""Unit tests for backbone training ops.

Note: Structure-only tests (checking hasattr/resource_keys) were removed as they
don't test actual behavior. Behavioral tests should be added here when needed.
"""

import pytest

from flowanalyzer.backbone.configs import EvaluateModelConfig, TrainModelConfig
from flowanalyzer.datasets.core.datasetmetadata import DatasetMetadata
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


# TODO: Add behavioral tests for backbone training ops
# The following ops need proper unit/integration tests:
# - load_datasets_metadata_op
# - get_dataset_files_op
# - train_backbone_model_op
# - evaluate_backbone_model_op
# - log_backbone_model_op
