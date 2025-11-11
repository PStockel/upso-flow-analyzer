"""Configuration classes for dataset generation."""

from dagster import Config


class BatchDatasetConfig(Config):
    """Configuration for batch processing of EMAT sensor data files."""

    sub_folder: str = "train"  # "train, test or val"


class TestReferenceConfig(Config):
    """Configuration for generating test reference data files for dataset."""

    filter_str: str = ""
    file_extension: str = ".csv"
