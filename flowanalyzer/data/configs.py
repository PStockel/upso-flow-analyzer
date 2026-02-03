"""Configurations for the benchmark model assets and operations."""

from abc import ABC, abstractmethod

from dagster import Config, ConfigurableResource


class EmatSensorFilesConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    start_time: str = "2025-08-22 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-08-23 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    filter_string: str = "mux_config"
    file_extension: str = ".hdf5"


class LoadReferencesConfig(Config):
    """
    Configuration for the reference loading.
    """

    filter_str: str | None = None
    file_extension: str = ".parquet"
    apply_well_filter: bool = False
    min_flowrate_per_phase: dict[str, float] = {  # noqa RUF012
        "water": 0.0,
        "oil": 0.0,
        "gas": 100.0,
    }
    max_flowrate_per_phase: dict[str, float] = {  # noqa RUF012
        "water": 10,
        "oil": 10,
        "gas": 220,
    }


class LoadMeasurementsConfig(Config):
    """Configuration for loading EMAT sensor data files."""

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


class PreprocessingConfig(ConfigurableResource, ABC):
    """Base class for preprocessing EMAT sensor data."""

    batch_size: int = 100  # Number of files to process in each batch
    sampling_fraction: float = 0.1  # Fraction of files to use for fitting parameters

    ascan_start: int = 5
    ascan_stop: int = 108
    a_scan_stride: int = 4
    num_of_partitions: int = 2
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
    normalization_metric: str = "max"  # Metric used for normalization

    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        # batch size and sampling fraction are not included here since they are not describing
        # properties of the generated fingerprints
        return {
            "ascan_start": self.ascan_start,
            "ascan_stop": self.ascan_stop,
            "a_scan_stride": self.a_scan_stride,
            "num_of_partitions": self.num_of_partitions,
            "measurements_to_load": self.measurements_to_load,
        }

    @abstractmethod
    def get_cleaning_config(self) -> CleaningConfig:
        """Configuration class for cleaning EMAT sensor data."""

    def get_load_measurements_config(self) -> LoadMeasurementsConfig:
        """Configuration for loading measurements from EMAT sensor data files."""
        return LoadMeasurementsConfig(measurements_to_load=self.measurements_to_load)

    def get_sampling_config(self) -> SamplingConfig:
        """Configuration class for sampling EMAT sensor data."""
        return SamplingConfig(
            ascan_start=self.ascan_start,
            ascan_stop=self.ascan_stop,
            a_scan_stride=self.a_scan_stride,
            num_of_partitions=self.num_of_partitions,
            save=False,
        )
