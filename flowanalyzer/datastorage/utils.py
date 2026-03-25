"""Utility functions for managing data storage resources."""

import os

from dagster import RunStatusSensorContext
from flowanalyzer.datastorage.azureblobdatastorage import AzureBlobDataStorage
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
    "camera_storage": "CAMERA_LOCATION",
    "export_model_storage": "EXPORT_MODEL_LOCATION",
    "output_delta_lake_storage": "OUTPUT_DELTA_LAKE_LOCATION",
}


def rebuild_storage_resources(
    run_config: dict, context: RunStatusSensorContext
) -> dict[str, DataStorage]:
    """
    Rebuilds the output storages for the given context.

    Args:
        run_config: The run configuration dictionary.
        context: The Dagster resource context for logging.

    Returns:
        A dictionary mapping storage names to their DataStorage instances.
    """
    storages = {}
    for key, resource_run_config in run_config["resources"].items():
        # lines added for better logging separation between resources
        context.log.info("--------------------------------")
        # resource_user_config is the configuration from the input yaml / launchpad for a resource
        resource_user_config = resource_run_config["config"]
        if "storage" not in key:
            context.log.info(f"No storage resource {key}. Skipping for storage rebuild.")
            continue
        context.log.info(
            f"Rebuilding storage for resource '{key}' with config: {resource_user_config}"
        )

        # get resource_user_config entry containing _base_path suffix
        base_path_keys = [k for k in resource_user_config.keys() if k.endswith("_base_path")]
        if len(base_path_keys) == 1:
            base_path = resource_user_config.get(base_path_keys[0])
        else:
            context.log.warning(
                f"Expected exactly one '_base_path' key for storage resource '{key}', "
                f"but found {len(base_path_keys)}: {base_path_keys}. Falling back to environment "
                f"variable if configured."
            )
            base_path = None
        if not base_path:
            env_var_name = STORAGE_ENV_VAR_BY_KEY.get(key)
            base_path = os.getenv(env_var_name)
            if not base_path:
                raise ValueError(f"Environment variable {env_var_name} for '{key}' is not set.")
            context.log.info(
                f"No base path for storage resource '{key}' configured."
                f" Loaded from base_path from environment variable '{env_var_name}'."
            )
        data_path = get_joined_path(
            base_path,
            [
                resource_user_config.get("sensor_id", ""),
                resource_user_config.get("subfolder", ""),
                resource_user_config.get("experiment_id", ""),
            ],
        )
        context.log.info(f"Rebuilding resource '{key}' with {base_path = } and {data_path = }")
        data_storage = create_data_storage(data_path)
        if isinstance(data_storage, AzureBlobDataStorage):
            context.log.info(
                f"Rebuilt Azure data storage for resource '{key}' at "
                f"path: '{data_storage.base_path}' and "
                f"container: '{data_storage.container_name}'"
            )
        else:
            context.log.info(f"Rebuilt data storage for {key} at path: {data_storage.base_path}")
        storages[key] = data_storage
    context.log.info("--------------------------------")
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
