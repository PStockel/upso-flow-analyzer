"""Configs for pretrained backbone model."""

from dagster import Config


class PretrainedModelConfig(Config):
    """Configuration class for the pretrained backbone model."""

    model_name: str = "bb-pretrainedresnet"
