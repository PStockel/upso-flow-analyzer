"""Dataset metadata operations."""

from logging import Logger
from pathlib import Path
from typing import Optional

import pandas as pd

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.configutils import are_configs_compatible
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import load_from_json, store_in_json


class DatasetMetadata:
    """Metadata for a dataset."""

    name: str
    logged_bscans: pd.DataFrame
    contained_runs: set[str]
    config: dict
    sub_dir: str

    def __init__(
        self,
        name: str,
        config: dict,
        sub_dir: str,
        logged_bscans: pd.DataFrame = pd.DataFrame(),
        contained_runs: Optional[set[str]] = None,
    ):
        """Initialize the DatasetMetadata object."""
        self.name = name
        self.logged_bscans = logged_bscans
        self.contained_runs = contained_runs if contained_runs is not None else set()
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
            "contained_runs": list(self.contained_runs) if not minimal else [],
            "config": self.config,
        }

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
            contained_runs=set(metadata_dict["contained_runs"]),
        )

    def update(self, logged_bscans: pd.DataFrame, run_id: str):
        """Update the DatasetMetadata with a new run and the corresponding bscans.
        Args:
            logged_bscans: DataFrame with the logged bscans of the new run.
            run_id: ID of the new run.
        """
        self.logged_bscans = pd.concat([self.logged_bscans, logged_bscans])
        self.contained_runs.add(run_id)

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


def save_dataset_metadata(
    dataset_metadata: DatasetMetadata,
    dataset_storage: DataStorage,
):
    """
    Log the dataset metadata in the given data storage.
    Metadata is stored in the subdirectory (full information) and in the root of the dataset
    (only config and name). Metadata in the root is used to store parameters that are
    the same for all subdirectories.

    Args:
        dataset_metadata: DatasetMetadata to store.
        dataset_storage: DataStorage to store the metadata in.
    """
    store_in_json(
        output_storage=dataset_storage,
        file_path=Path(
            *[dataset_metadata.name, dataset_metadata.sub_dir, Filenames.dataset_metadata]
        ),
        data=dataset_metadata.to_dict(minimal=False),
    )

    store_in_json(
        output_storage=dataset_storage,
        file_path=Path(*[dataset_metadata.name, Filenames.dataset_metadata]),
        data=dataset_metadata.to_dict(minimal=True),
    )


def load_dataset_metadata(
    dataset_storage: DataStorage, name: str, sub_dir: Optional[str] = None
) -> DatasetMetadata:
    """
    Load metadata of a dataset stored in the given data storage and sub dir.

    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Optional subdirectory of the dataset.
    Returns:
        DatasetMetadata: The loaded dataset metadata.
    Raises:
        FileNotFoundError: If the metadata file does not exist at given storage.
    """

    file_path = (
        Path(*[name, sub_dir, Filenames.dataset_metadata])
        if sub_dir
        else Path(*[name, Filenames.dataset_metadata])
    )

    if dataset_storage.exists(file_path):
        metadata = DatasetMetadata.from_dict(
            load_from_json(
                input_storage=dataset_storage,
                file_path=file_path,
            )
        )
        return metadata
    else:
        raise FileNotFoundError(f"Metadata file not found for dataset {name} in {sub_dir}.")


def load_or_create_dataset_metadata(
    dataset_storage: DataStorage,
    name: str,
    sub_dir: str,
    config: dict,
    logger: Logger,
) -> DatasetMetadata:
    """
    Load metadata of a dataset stored in the given data storage and sub dir.
    If metadata exists, the config is checked for compatibility with the previous config.
    If no metadata exists for dataset and subset, a new DatasetMetadata object is created.

    Args:
        dataset_storage: DataStorage to load the metadata from.
        name: Name of the dataset.
        sub_dir: Subdirectory of the dataset, representing the dataset name, e.g. train, test, val.
        config: Configuration of the dataset.
        logger: Logger.
    Returns:
        DatasetMetadata: The loaded or newly created dataset metadata.
    Raises:
        ValueError: If the existing metadata config is not compatible with the current config.
    """

    # if dataset data was already processed before, load the dataset-specific metadata and check
    # if the config matches
    if dataset_storage.exists(Path(*[name, sub_dir, Filenames.dataset_metadata])):
        metadata = load_dataset_metadata(
            dataset_storage=dataset_storage, name=name, sub_dir=sub_dir
        )
        logger.info(f"Dataset '{name}' metadata for subset '{sub_dir}' found. Checking config.")
        if (
            are_configs_compatible(
                reference_config=metadata.config, current_config=config, logger=logger
            )
            is False
        ):
            raise ValueError(
                f"Existing metadata config for dataset '{name}' does not match the "
                f"current config of subset '{sub_dir}'. Change the subset config to match the "
                f"previous config of the dataset or generate new dataset."
            )
        logger.info(f"Dataset '{name}' config for subset {sub_dir} validated.")
        return metadata
    # if no dataset-specific metadata exists, check if a global metadata exists
    # and check if the config matches
    elif dataset_storage.exists(Path(*[name, Filenames.dataset_metadata])):
        logger.info(
            f"Dataset '{name}' metadata for subset '{sub_dir}' not found. Checking global "
            f"dataset metadata."
        )
        ref_metadata = load_dataset_metadata(
            dataset_storage=dataset_storage, name=name, sub_dir=None
        )
        if (
            are_configs_compatible(
                reference_config=ref_metadata.config, current_config=config, logger=logger
            )
            is False
        ):
            raise ValueError(
                f"Existing metadata config of dataset '{name}' does not match the current config"
                f"for subset '{sub_dir}'. Change the subset config to match the global config "
                "or generate new dataset."
            )
        logger.info(
            f"No dataset config for dataset {sub_dir} found, but config matches the "
            f"previous global dataset config. New dataset metadata for subset '{sub_dir}' "
            f"will be created."
        )
    else:
        logger.info(
            f"No existing metadata found for dataset '{name}'. "
            f"Creating new dataset metadata for subset '{sub_dir}'."
        )
    return DatasetMetadata(name=name, config=config, sub_dir=sub_dir)
