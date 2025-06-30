"""Configurations for the preprocessing pipeline."""

from dagster import Config

from flowanalyzer.utils.filenames import Dirnames


class FilesConfig(Config):
    """Configuration for finding input files."""

    input_dir: str = Dirnames.iq_raw
    start_time: str = "2025-03-07 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-03-07 11:00:59"  # Format: "%Y-%m-%d %H:%M:%S"
    config_type: str = "short_config"
    file_pattern: str = "*.hdf5*"


class CleanEmatSensorDataConfig(Config):
    """Configuration class for cleaning EMAT sensor data."""

    interpolate: bool = False
    interpolation_type: str = "mean"


class SampleEmatSensorDataConfig(Config):
    """Configuration class for sampling EMAT sensor data."""

    ascan_stride: int = 12
    ascan_start: int = 5
    ascan_stop: int = 108  # max: 113
    bscan_len: int = 2608
    bscan_stride: int = 1304  # half of bscan_len
    apply_mean: bool = True

    # todo: checks
    # ascan_stop must be dividable by ascan_stride
    # bscan_stride should be half of bscan_len


class ModelConfig(Config):
    """Configuration class for the encoder."""

    id: str = "resnet_encoder_v0"
    type: str = "resnet"
