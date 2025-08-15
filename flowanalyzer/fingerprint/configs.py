"""Configs for fingerprint generation of EMAT sensor data."""

from typing import Any

from dagster import Config


class ModelConfig(Config):
    """Configuration class for the encoder."""

    model_id: str = "resnet_encoder_v1"
    model_type: str = "resnet"
    model_params: dict[str, Any] = {"default": "default"}  # For ResNetAutoEncoder  # noqa: RUF012
    # model_params: ClassVar[dict] = {  # For CustomAutoEncoder
    #    "input_dim": 1141652,
    #    "hidden_dim": 128,
    #    "encoding_dim": 15,
    #    "output_dim": 1141652,
    # }


class ModelTrainConfig(ModelConfig):
    """Configuration class for the encoder training."""

    epochs: int = 10
    batch_size: int = 5
    learning_rate: float = 1e-3


class ReductionConfig(Config):
    """Configuration class for reduction."""

    dims_to_keep: int = 100


class PostprocessingParametersConfig(Config):
    """Configuration class for post-processing."""

    reset_parameters: bool = True
