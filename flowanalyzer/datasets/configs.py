"""Configuration classes for dataset generation."""

from dagster import Config


class PreprocessingConfig(Config):
    """Configuration for preprocessing EMAT sensor data files."""

    batch_size: int = 10  # Number of files to process in each batch
    sub_folder: str = "train"  # "train, test or val"


class TestReferenceConfig(Config):
    """Configuration for preprocessing EMAT sensor data files."""

    filter_str: str = ""
    file_extension: str = ".csv"
