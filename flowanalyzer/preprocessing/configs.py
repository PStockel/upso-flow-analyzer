"""Configurations for the preprocessing pipeline."""

from typing import ClassVar

from dagster import Config

from flowanalyzer.utils.filenames import Dirnames


class FilesConfig(Config):
    """Configuration for finding input files."""

    input_dir: str = Dirnames.iq_raw
    start_time: str = "2025-03-07 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-03-07 11:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    config_type: str = "short_config"
    file_pattern: str = "*.hdf5*"


class LoadEmatSensorDataConfig(Config):
    """Configuration class for loading EMAT sensor data."""

    measurements_to_load: ClassVar[list[str]] = [
        "04F_04F_00",
        "04F_04F_01",
        "04F_04F_02",
        "04F_04F_03",
        "04F_04F_04",
        "04F_04F_05",
        "04F_04F_06",
        "04F_04F_07",
        "04F_04F_08",
        "04F_08B_01",
        "03F_11B_01",
        "11B_11B_01",
        "07F_11B_01",
        "02F_14B_01",
        "02F_02F_01",
        "01F_09B_01",
        "06F_10B_01",
    ]


class NormalizationParametersConfig(Config):
    """Configuration for training/fitting the parameters for normalization."""

    window_size: int = 100
    reset_parameters: bool = True


class CleanEmatSensorDataConfig(Config):
    """Configuration class for cleaning EMAT sensor data."""

    interpolate: bool = True
    interpolation_type: str = "nearest"


class SampleEmatSensorDataConfig(Config):
    """Configuration class for sampling EMAT sensor data."""

    ascan_start: int = 5
    ascan_stop: int = 108
    a_scan_stride: int = 4
    num_of_partitions: int = 2
