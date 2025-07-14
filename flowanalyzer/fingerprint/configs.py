"""Configs for fingerprint generation of EMAT sensor data."""

from dagster import Config


class ModelConfig(Config):
    """Configuration class for the encoder."""

    id: str = "resnet_encoder_v1"
    type: str = "resnet"


class ReductionConfig(Config):
    """Configuration class for reduction."""

    dims_to_keep: int = 10


class PostprocessingParametersConfig(Config):
    """Configuration class for post-processing."""

    reset_parameters: bool = True
