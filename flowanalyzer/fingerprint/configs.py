"""Configs for fingerprint generation of EMAT sensor data."""

from dagster import Config


class NormalizationParametersConfig(Config):
    """Configuration for training/fitting the parameters for normalization."""

    update_factor: float = 1.0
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
    run_id: str = ""
    registered_model_name: str = "ResNet18"  # "ResNet18_PTN08_LCUFosterSeparator801_July25"
    version: int = 3
    alias: str = "champion"


class PostprocessingConfig(Config):
    """Configuration class for post-processing."""

    fit_postprocessing: bool = True
    reset_parameters: bool = True
    dims_to_keep: int = 100


class FingerprintProcessingConfig(Config):
    """Configuration class for fingerprint post-processing."""

    apply_postprocessing: bool = True
    batch_size: int = 5
