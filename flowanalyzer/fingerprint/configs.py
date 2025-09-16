"""Configs for fingerprint generation of EMAT sensor data."""

from typing import Any

from dagster import Config


class NormalizationParametersConfig(Config):
    """Configuration for training/fitting the parameters for normalization."""

    window_size: int = 100
    reset_parameters: bool = True


class CleaningConfig(Config):
    """Configuration class for cleaning EMAT sensor data."""

    interpolate: bool = True
    interpolation_type: str = "nearest"


class SamplingConfig(Config):
    """Configuration class for sampling EMAT sensor data."""

    ascan_start: int = 5
    ascan_stop: int = 108
    a_scan_stride: int = 4
    num_of_partitions: int = 2
    save: bool = False


class ModelConfig(Config):
    """Configuration class for the encoder."""

    model_class: str = "ResNetAutoEncoder"
    model_id: str = ""
    model_name: str = "ResNet18"
    model_params: dict[str, Any] = {"default": "default"}  # For ResNetAutoEncoder  # noqa: RUF012
    version: int = 1


class PostprocessingConfig(Config):
    """Configuration class for post-processing."""

    reset_parameters: bool = True
    dims_to_keep: int = 100
