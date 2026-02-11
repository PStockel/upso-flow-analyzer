"""Unit tests for pretrained model registration ops."""

import pytest

from flowanalyzer.model.configs import PretrainedModelConfig
from flowanalyzer.model.ops.registration import register_pretrained_backbone_op


@pytest.fixture
def mock_pretrained_config():
    """Create mock pretrained model configuration."""
    return PretrainedModelConfig(
        model_name="bb-pretrainedresnet",
    )


def test_register_pretrained_backbone_op_structure():
    """Test that register_pretrained_backbone_op has correct structure."""
    assert hasattr(register_pretrained_backbone_op, "required_resource_keys")
    assert "mlflow_resource" in register_pretrained_backbone_op.required_resource_keys


def test_pretrained_config_defaults():
    """Test PretrainedModelConfig has correct default values."""
    config = PretrainedModelConfig()
    assert config.model_name == "bb-pretrainedresnet"


def test_pretrained_config_custom_model():
    """Test PretrainedModelConfig accepts custom model name."""
    config = PretrainedModelConfig(model_name="bb-pretrainedvit")
    assert config.model_name == "bb-pretrainedvit"
