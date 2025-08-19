"""Configurations for the preprocessing pipeline."""

from dagster import Config


class LoadEmatSensorDataConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    start_time: str = "2025-07-01 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-07-01 03:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    filter_string: str = "mux_config"
    file_extension: str = ".hdf5"
    measurements_to_load: list[str] = [  # noqa: RUF012
        "04F_04F_00",
        "03F_03F_00",
        "02F_02F_00",
        "01F_01F_00",
        "00F_00F_00",
        "04F_12B_00",
        "03F_11B_00",
        "02F_10B_00",
        "01F_09B_00",
        "00F_08B_00",
        "07F_11B_00",
        "11B_07F_00",
        "02F_14B_00",
        "14B_02F_00",
        "06F_10B_00",
        "10B_02F_00",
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
    save: bool = False
