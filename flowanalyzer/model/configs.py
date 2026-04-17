"""Configuration classes for pretrained backbone model registration."""

from typing import Any

from dagster import Config


class PretrainedModelConfig(Config):
    """Configuration class for the pretrained backbone model."""

    model_name: str = "bb-pretrainedresnet"
    model_params: dict[str, Any] = {}  # noqa: RUF012
