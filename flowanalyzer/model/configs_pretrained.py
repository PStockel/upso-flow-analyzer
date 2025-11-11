"""Config for the pretrained model registration"""

from dagster import Config


class PretrainedResNetConfig(Config):
    """Configuration for using a pretrained ResNet model."""

    model_name: str = "Pretrained_ResNet18"  # Name of the ResNet model, e.g., "ResNet18"


class PretrainedViTConfig(Config):
    """Configuration for using a pretrained ResNet model."""

    model_name: str = "Pretrained_vit_b_16"  # Name of the ResNet model, e.g., "ResNet18"
