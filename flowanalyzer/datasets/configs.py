"""Configuration classes for dataset generation."""

from dagster import Config
from flowanalyzer.data.configs import CleaningConfig, EmatSensorFilesConfig, PreprocessingConfig
from flowanalyzer.utils.filenames import Dirnames


class BatchDatasetConfig(Config):
    """Configuration for batch processing of EMAT sensor data files."""

    sub_folder: str = Dirnames.train_dataset  # "train, test or val"


class TestReferenceConfig(Config):
    """Configuration for generating test reference data files for dataset."""

    file_extension: str = "parquet"
    separator_id: str = ""
    well_id: str = ""


class TemperatureDataConfig(Config):
    """Configuration for loading temperature data."""

    enable_temperature_correction: bool = False
    latitude: float = 48.04951  # Default latitude (e.g., North Dakota)
    longitude: float = -103.42707  # Default longitude (e.g., North Dakota)


class LoadDatasetConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    name: str = "backbone_dataset"
    version: int = 0


class DatasetPipelineConfig(PreprocessingConfig):
    """Configuration for preprocessing EMAT sensor data files in Dataset pipeline.

    When ``version`` is None (the default), the system automatically detects the latest
    compatible version or creates a new version if the config is incompatible.
    Set ``version`` to an explicit integer to target a specific dataset version.
    """

    dataset_name: str = "backbone_dataset"
    version: int | None = None
    enable_temperature_correction: bool = False
    latitude: float = 48.04951  # Default latitude (e.g., North dakota)
    longitude: float = -103.42707  # Default longitude (e.g., North dakota)

    def get_dataset_name(self) -> str:
        """Get the name of the dataset."""
        return self.dataset_name

    def get_dataset_version(self) -> int | None:
        """Get the version of the dataset. None means auto-detect/increment."""
        return self.version

    def get_temperature_data_config(self) -> TemperatureDataConfig:
        """Configuration for loading temperature data."""
        return TemperatureDataConfig(
            enable_temperature_correction=self.enable_temperature_correction,
            latitude=self.latitude,
            longitude=self.longitude,
        )

    def get_cleaning_config(self) -> CleaningConfig:
        """Configuration class for cleaning EMAT sensor data."""
        return CleaningConfig(interpolate=True, interpolation_type="nearest")

    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        # latitude and longitude are not included here since they are not describing
        # properties of the generated dataset
        return {
            **super().to_dict(),
            "dataset_name": self.dataset_name,
            "interpolation_type": "nearest",
            "interpolate": True,
            "enable_temperature_correction": self.enable_temperature_correction,
        }


class DatasetGenerationConfig(Config):
    """Configuration for dataset generation op-based job.

    Note: This config class is currently not used by job_generate_dataset.
    The job uses individual op configs instead. This may be used in the future
    for a unified job configuration interface.
    """

    sensor_files: EmatSensorFilesConfig
    batch: BatchDatasetConfig
    test_references: TestReferenceConfig


class MPFloopReferenceConfig(Config):
    """Configuration for MPF loop data."""

    laboratory_run: bool = True  # Flag whether current data acquisition was done on MPFloop
    mpfloop_filter_str: str = ""
    mpfloop_file_extension: str = ".csv"
    camera_filter_str: str = ""
    camera_file_extension: str = ".hdf5"
