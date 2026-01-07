"""Utility functions for managing data storage resources."""

import os

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path

# Mapping of storage resource keys to their respective environment variables.
STORAGE_ENV_VAR_BY_KEY: dict[str, str] = {
    "emat_input_storage": "INPUT_DATA_LOCATION",
    "datahandler_input_storage": "INPUT_DATA_LOCATION",
    "output_storage": "OUTPUT_DATA_LOCATION",
    "configuration_storage": "OUTPUT_DATA_LOCATION",
    "reference_storage": "REFERENCE_DATA_LOCATION",
    "reference_output_storage": "REFERENCE_OUTPUT_DATA_LOCATION",
    "dataset_storage": "DATASET_LOCATION",
}


def rebuild_storage_resources(run_config) -> dict[str, DataStorage]:
    """
    Rebuilds the output storages for the given context.

    Args:
        run_config (dict): The run configuration dictionary.

    Returns:
        dict[str, DataStorage]: A dictionary mapping storage names to their DataStorage instances.
    """
    storages = {}
    for key in run_config["resources"].keys():
        storage_config = run_config["resources"][key]["config"]
        storage_name_prefix = key.split("_")[0]

        subfolder = storage_config.get("subfolder", "wf") if storage_name_prefix == "input" else ""
        base_path = storage_config.get(f"{storage_name_prefix}_base_path", "")
        if "storage" in key:
            env_var_name = STORAGE_ENV_VAR_BY_KEY.get(key)
            if not env_var_name:
                raise ValueError(f"Unknown storage key {key}. Cannot determine data location.")
            data_location = os.getenv(env_var_name)
            if not data_location:
                raise ValueError(f"Environment variable {env_var_name} for {key} is not set.")
            data_location_base_path = os.path.join(data_location, base_path)
        else:
            data_location_base_path = base_path
        data_path = get_joined_path(
            data_location_base_path,
            [
                storage_config.get("sensor_id", ""),
                subfolder,
                storage_config.get("experiment_id", ""),
            ],
        )
        storages[key] = create_data_storage(data_path)

    return storages


def get_output_storage(storages: dict[str, DataStorage]) -> DataStorage:
    """
    Retrieves the output storage from the given storage resources.

    Args:
        storages (dict[str, DataStorage]): The storage resources.

    Returns:
        DataStorage: The output storage instance.
    """
    if not storages:
        raise ValueError("No storage resources available to get output storage from.")
    keys = ["output_storage", "dataset_storage"]
    # Try to get the output storage, if not found, try dataset storage
    for key in keys:
        if key in storages:
            return storages[key]
    raise ValueError("No valid output storage found.")
