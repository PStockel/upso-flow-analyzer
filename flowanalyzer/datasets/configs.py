"""Configuration classes for dataset generation."""

from dagster import Config


class LoadEmatSensorFilesConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    start_time: str = "2025-08-22 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-08-23 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    filter_string: str = "mux_config"
    file_extension: str = ".hdf5"


class PreprocessingConfig(Config):
    """Configuration for preprocessing EMAT sensor data files."""

    batch_size: int = 10  # Number of files to process in each batch
    sub_folder: str = "train"  # "train, test or val"


class TestReferenceConfig(Config):
    """Configuration for preprocessing EMAT sensor data files."""

    filter_str: str = ""
    file_extension: str = ".csv"
