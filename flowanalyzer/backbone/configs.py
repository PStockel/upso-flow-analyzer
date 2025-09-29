"""Configuration classes for the backbone training pipeline."""

from typing import Any

from dagster import Config, ConfigurableResource

from flowanalyzer.fingerprint.configs import (
    CleaningConfig,
    SamplingConfig,
)


class PreprocessingConfig(Config):
    """Configuration for preprocessing EMAT sensor data files."""

    batch_size: int = 10  # Number of files to process in each batch
    sub_folder: str = "train"  # "train, test or val "


class TrainModelConfig(Config):
    """Configuration for training the backbone model."""

    epochs: int = 50
    learning_rate: float = 0.001
    batch_size: int = 32
    channeled_bscans: bool = True  # If True, train model with 2*N channels, else 2 (N real, N imag)
    sampling_factor: float = 1.0  # Factor to reduce the number of samples processed
    model_id: str = "emat_resnet_autoencoder"  # Name for the trained model
    model_params: dict[str, Any] = {  # noqa RUF012
        "input_size": (128, 103),  # shape of input bscans
        "in_channels": 16 * 2,  # num_of_measurements x 2 (real + complex)
        "out_channels": 16 * 2,  # num_of_measurements x 2 (real + complex),
        "base_channels": 64,  # number of base channels after first conv
        "num_stages": 3,  # number of stages
        "blocks_per_stage": 1,  # number of residual blocks per stage
        "latent_dim": 256,  # encoding dimensions
    }


class PretrainedResNetConfig(Config):
    """Configuration for using a pretrained ResNet model."""

    model_id: str = "resnet_autoencoder"  # Identifier for the pretrained model
    model_name: str = "Pretrained_ResNet18"  # Name of the ResNet model, e.g., "ResNet18"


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


class LoadEmatSensorFilesConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    start_time: str = "2025-08-22 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-08-23 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    filter_string: str = "mux_config"
    file_extension: str = ".hdf5"


class LoadDatasetConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    name: str = "backbone_dataset"
    version: int = 0


class DatasetPipelineConfig(ConfigurableResource):
    """Class for simplifying reference data preprocessing configuration in UI launchpad."""

    dataset_name: str = "backbone_dataset"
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

    def get_dataset_name(self) -> str:
        """Get the name of the dataset."""
        return self.dataset_name

    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            "ascan_start": self.ascan_start,
            "ascan_stop": self.ascan_stop,
            "a_scan_stride": self.a_scan_stride,
            "num_of_partitions": self.num_of_partitions,
            "measurements_to_load": self.measurements_to_load,
        }

    def get_load_measurements_config(self) -> LoadMeasurementsConfig:
        """Configuration for loading measurements from EMAT sensor data files."""
        return LoadMeasurementsConfig(measurements_to_load=self.measurements_to_load)

    def get_cleaning_config(self) -> CleaningConfig:
        """Configuration class for cleaning EMAT sensor data."""
        return CleaningConfig(interpolate=True, interpolation_type="nearest")

    def get_sampling_config(self) -> SamplingConfig:
        """Configuration class for sampling EMAT sensor data."""
        return SamplingConfig(
            ascan_start=self.ascan_start,
            ascan_stop=self.ascan_stop,
            a_scan_stride=self.a_scan_stride,
            num_of_partitions=self.num_of_partitions,
            save=False,
        )
