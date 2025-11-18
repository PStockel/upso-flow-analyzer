"""Configs for fingerprint generation of EMAT sensor data."""

from abc import ABC, abstractmethod

from dagster import Config, ConfigurableResource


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


class ModelConfig(Config):
    """Configuration class for the encoder."""

    run_id: str = ""
    registered_model_name: str = "bb-pretrainedresnet"
    version: int = 0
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


class ModelLoggingConfig(Config):
    """Configuration class for logging the model."""

    register_model: bool = False


class PreprocessingConfig(ConfigurableResource, ABC):
    """Base class for preprocessing EMAT sensor data."""

    batch_size: int = 10  # Number of files to process in each batch
    sampling_fraction: float = 0.5  # Fraction of files to use for fitting parameters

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


class FPPreprocessingConfig(PreprocessingConfig):
    """Configuration class for preprocessing EMAT sensor data for FP fitting."""

    interpolate: bool = True
    interpolation_type: str = "nearest"
    reset_parameters: bool = True
    fit_postprocessing: bool = True
    pca_dims_to_keep: int = 100

    def get_cleaning_config(self) -> CleaningConfig:
        """Configuration class for cleaning EMAT sensor data."""
        return CleaningConfig(
            interpolate=self.interpolate, interpolation_type=self.interpolation_type
        )

    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            **super().to_dict(),
            "interpolate": self.interpolate,
            "interpolation_type": self.interpolation_type,
            "reset_parameters": self.reset_parameters,
            "fit_postprocessing": self.fit_postprocessing,
            "pca_dims_to_keep": self.pca_dims_to_keep,
        }
