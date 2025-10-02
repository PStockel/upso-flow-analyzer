"""Dataset operations and classes for the backbone training pipeline."""

import random
from logging import Logger
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import IterableDataset

from flowanalyzer.backbone.configs import DatasetPipelineConfig
from flowanalyzer.data.sensor.bscan import BScan, load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.configutils import are_configs_compatible
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import load_from_json, store_in_json


class DatasetMetadata:
    """Metadata for a dataset."""

    name: str
    logged_bscans: pd.DataFrame
    contained_runs: list[str]
    config: dict
    sub_dir: str

    def __init__(
        self,
        name: str,
        config: dict,
        sub_dir: str,
        logged_bscans: pd.DataFrame = pd.DataFrame(),
        contained_runs: list[str] = [],
    ):
        """Initialize the DatasetMetadata object."""
        self.name = name
        self.logged_bscans = logged_bscans
        self.contained_runs = contained_runs
        self.config = config
        self.sub_dir = sub_dir

    def to_dict(self, minimal: bool = True):
        """
        Convert the DatasetMetadata to a dictionary. All fields are included unless minimal is
        set to True. Then sub_dir, logged_bscans and contained_runs are returned as default values.

        Args:
            minimal: Excludes sub_dir, logged_bscans and contained_runs in the
                dictionary for a minimal representation.
        Returns:
            dict: Dictionary representation of the DatasetMetadata.
        """
        return {
            "name": self.name,
            "sub_dir": self.sub_dir if not minimal else "",
            "logged_bscans": self.logged_bscans.to_dict(orient="records") if not minimal else [],
            "contained_runs": self.contained_runs if not minimal else [],
            "config": self.config,
        }

    def log_dataset(self, dataset_storage: DataStorage):
        """
        Log the dataset metadata in the given data storage.
        Metadata is stored in the subdirectory (full information) and in the root of the dataset
        (only config and name). Metadata in the root is used to store parameters that are
        similar for all subdirectories.

        Args:
            dataset_storage: DataStorage to store the metadata in.
        """
        store_in_json(
            output_storage=dataset_storage,
            file_path=Path(*[self.name, self.sub_dir, Filenames.dataset_metadata]),
            data=self.to_dict(minimal=False),
        )

        store_in_json(
            output_storage=dataset_storage,
            file_path=Path(*[self.name, Filenames.dataset_metadata]),
            data=self.to_dict(minimal=True),
        )

    @classmethod
    def from_dict(cls, metadata_dict: dict) -> "DatasetMetadata":
        """
        Create a DatasetMetadata object from a dictionary.

        Args:
            metadata_dict: Dictionary containing the dataset metadata.
        """
        return cls(
            name=metadata_dict["name"],
            config=metadata_dict["config"],
            sub_dir=metadata_dict["sub_dir"],
            logged_bscans=pd.DataFrame(metadata_dict["logged_bscans"]),
            contained_runs=metadata_dict["contained_runs"],
        )

    @classmethod
    def load(
        cls, dataset_storage: DataStorage, name: str, sub_dir: str | Path | None = None
    ) -> "DatasetMetadata":
        """Load the dataset metadata from the given data storage.
        Args:
            dataset_storage: DataStorage to load the metadata from.
            name: Name of the dataset.
            sub_dir: Subdirectory of the dataset. If None, load from root directory.
        """
        file_path = (
            Path(*[name, sub_dir, Filenames.dataset_metadata])
            if sub_dir
            else Path(*[name, Filenames.dataset_metadata])
        )
        try:
            metadata = load_from_json(
                input_storage=dataset_storage,
                file_path=file_path,
            )
            return cls.from_dict(metadata)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"Metadata file not found at {file_path}.") from e

    def update(self, logged_bscans: pd.DataFrame, run_id: str):
        """Update the DatasetMetadata with a new run and the corresponding bscans.
        Args:
            logged_bscans: DataFrame with the logged bscans of the new run.
            run_id: ID of the new run.
        """
        self.logged_bscans = pd.concat([self.logged_bscans, logged_bscans])
        self.contained_runs.append(run_id)


def load_dataset_metadata(dataset_storage: DataStorage, name: str, sub_dir: str) -> DatasetMetadata:
    """Load metadata of a dataset stored in the given data storage and sub dir.
    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Subdirectory of the dataset.
    Returns:
        DatasetMetadata: The loaded dataset metadata.
    """

    if dataset_storage.exists(Path(*[name, sub_dir, Filenames.dataset_metadata])):
        metadata = DatasetMetadata.load(dataset_storage=dataset_storage, name=name, sub_dir=sub_dir)
        return metadata
    else:
        raise FileNotFoundError(f"Metadata file not found for dataset {name} in {sub_dir}.")


def load_or_create_dataset_metadata(
    dataset_storage: DataStorage,
    name: str,
    sub_dir: str,
    config: dict,
    logger: Logger | None = None,
) -> DatasetMetadata:
    """Load metadata if dataset already exists and if the config matches with the input config,
    otherwise create new metadata object.
    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Subdirectory of the dataset.
        config: Configuration of the dataset.
        logger: Logger.
    Returns:
        DatasetMetadata: The loaded or newly created dataset metadata.
    """

    if dataset_storage.exists(Path(*[name, sub_dir, Filenames.dataset_metadata])):
        metadata = DatasetMetadata.load(dataset_storage=dataset_storage, name=name, sub_dir=sub_dir)
        if (
            are_configs_compatible(
                reference_config=metadata.config, current_config=config, logger=logger
            )
            is False
        ):
            raise ValueError(
                "Loaded dataset metadata config does not match the current config. "
                "Change the config to config of dataset or generate new dataset"
            )
        return metadata
    elif dataset_storage.exists(Path(*[name, Filenames.dataset_metadata])):
        ref_metadata = DatasetMetadata.load(
            dataset_storage=dataset_storage, name=name, sub_dir=None
        )
        if (
            are_configs_compatible(
                reference_config=ref_metadata.config, current_config=config, logger=logger
            )
            is False
        ):
            raise ValueError(
                "Loaded dataset metadata config does not match the current config. "
                "Change the config to config of dataset or generate new dataset"
            )
        return DatasetMetadata(name=name, config=config, sub_dir=sub_dir)
    else:
        if logger:
            logger.info(f"Creating new dataset metadata for dataset {name} in {sub_dir}.")
        return DatasetMetadata(name=name, config=config, sub_dir=sub_dir)


def get_sampling_factor(sensor_files: list[EmatSensorDataFile]) -> float:
    """Calculate the sampling factor based on the number of registered raw sensor files and the
    maximum number of measurements that can be processed (dependent on machine but currently set to
    2 hours).
    Args:
        sensor_files: List of registered raw sensor files.
    Returns: Sampling factor between 0 and 1.
    """
    max_meas_num = 2.0 * 3600 / 66
    meas_num = len(sensor_files) * 10
    sampling_factor = min(1.0, max_meas_num / meas_num)
    return sampling_factor


def get_dataset_config(
    sensor_files: list[EmatSensorDataFile], dataset_config: DatasetPipelineConfig
) -> dict:
    """Generate dataset config based on the registered raw sensor files and pipeline config.
    Args:
        sensor_files: List of registered raw sensor files.
        dataset_config: DatasetPipelineConfig object.
    Returns:
        dict: Dataset configuration dictionary.
    """
    dataset_config = dataset_config.to_dict()

    example_file = sensor_files[0]
    filter_str = example_file.config_type
    file_extension = Path(example_file.filepath).suffix
    dataset_config["file_extension"] = file_extension
    dataset_config["filter_str"] = filter_str
    return dataset_config


class BscanDataset(IterableDataset):
    """Iterable dataset for B-scans loaded from EMAT sensor data files."""

    dataset_metadata: DatasetMetadata
    files: list[EmatSensorDataFile]
    sampling_factor: float
    shuffle: bool
    measurements_to_load: list[str]

    def __init__(
        self,
        dataset_metadata: DatasetMetadata,
        files: list[EmatSensorDataFile],
        measurements_to_load: list[str],
        shuffle: bool = False,
        sampling_factor: float = 1.0,
    ):
        """Initialize the BscanDataset."""
        self.dataset_metadata = dataset_metadata
        self.files = files
        self.sampling_factor = sampling_factor
        self.shuffle = shuffle
        self.measurements_to_load = measurements_to_load

    def __iter__(self):
        """Iterate over the B-scans in the dataset."""
        # Open file in read mode and yield each line
        if self.shuffle:
            random.shuffle(self.files)
        for file in self.files:
            bscans_loaded = load_bscans_from_file_list(
                sensor_files=[file],
                measurements_to_load=self.measurements_to_load,
                sampling_factor=self.sampling_factor,
                cleaned=True,
            )
            yield bscans_loaded


def collate_bscans(batch: list[list[BScan]]) -> torch.Tensor:
    """Collate a list of B-scan data objects into a batched tensor with two channels (real, imag).
    Args:
         batch: List of lists of BScan objects to collate.
    Returns:
         Batched tensor of shape (batch_size, 2, measurements, bscan length, ascan length).
    """
    real = torch.from_numpy(
        np.stack([bscan.scan_data.real for bscan_list in batch for bscan in bscan_list])
    ).float()
    real = real.view(real.shape[0] * real.shape[1], 1, real.shape[2], real.shape[3])
    imag = torch.from_numpy(
        np.stack([bscan.scan_data.imag for bscan_list in batch for bscan in bscan_list])
    ).float()
    imag = imag.view(imag.shape[0] * imag.shape[1], 1, imag.shape[2], imag.shape[3])
    return torch.stack([real, imag], dim=1)


def collate_channeled_bscans(batch: list[list[BScan]]) -> torch.Tensor:
    """Collate a list of B-scan data objects into a batched tensor with two Nx2 channels
    Args:
         batch: List of lists of BScan objects to collate.
    Returns:
         Batched tensor of shape (batch_size, 2, measurements, bscan length, ascan length).
    """
    real = np.stack([bscan.scan_data.real for bscan_list in batch for bscan in bscan_list])
    imag = np.stack([bscan.scan_data.imag for bscan_list in batch for bscan in bscan_list])
    combined = np.stack([real, imag], axis=2).reshape(
        real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
    )
    return torch.from_numpy(combined).float()
