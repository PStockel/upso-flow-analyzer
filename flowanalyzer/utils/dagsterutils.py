"""Module for utility functions for dagster ops, assets, and jobs."""

import datetime
import getpass
import os
from typing import Any

from dagster import AssetExecutionContext, OpExecutionContext
from flowanalyzer.utils.coderversion import get_code_version


def get_run_config_from_schema(context: AssetExecutionContext | OpExecutionContext) -> dict:
    """
    Retrieves the run configuration from the Dagster execution context's job definition schema.
    Args:
        context (AssetExecutionContext|OpExecutionContext): The Dagster execution context.
    Returns:
        dict: The run configuration dictionary.
    """
    fields = context.job_def.run_config_schema.config_type.fields

    config_dict = {}
    config_dict["resources"] = {}
    for key, value in fields["resources"].default_value.items():
        if "config" in value and len(value["config"]) > 0:
            config_dict["resources"][key] = value
    config_dict["ops"] = {}
    for key, value in fields["ops"].default_value.items():
        if "config" in value and len(value) > 0:
            config_dict["ops"][key] = value
    return config_dict


def get_run_config(context: AssetExecutionContext | OpExecutionContext) -> dict:
    """
    Retrieves the run configuration from the Dagster execution context.

    Args:
        context (AssetExecutionContext|OpExecutionContext): The Dagster execution context.
    Returns:
        dict: The run configuration dictionary.
    """
    run = context.dagster_run
    run_config = run.run_config if run else {}
    if not run_config:
        run_config = get_run_config_from_schema(context)
    return run_config


def get_output_experiment_dir(
    context: AssetExecutionContext,
    model_name: str | None = None,
    sub_folder_name: str | None = None,
) -> str:
    """
    Constructs or finds the run-specific output directory.

    If model_name is provided:
        Creates a new directory named "{sanitized_model_name}_{run_timestamp}".
    If model_name is NOT provided:
        1. Extracts the run's timestamp.
        2. Searches for an existing subfolder in EXPERIMENT_LOCATION/sub_folder_name
           that exactly matches this timestamp.
        3. If exactly one such folder is found, it is used as the output directory.
        4. If zero or more than one such folders are found, a ValueError is raised.

    Args:
        context (AssetExecutionContext): The Dagster execution context, providing run details.
        model_name (Optional[str]): The name of the model being benchmarked. Can be None.
        sub_folder_name (str): An optional subfolder name (default is the first asset group name").

    Returns:
        str: The full path to the run-specific output directory.

    Raises:
        ValueError: If EXPERIMENT_LOCATION environment variable is not set,
                    or if model_name is None and the timestamp-based folder lookup fails.
    """
    experiment_location = os.getenv("EXPERIMENT_LOCATION")
    if not experiment_location:
        raise ValueError("EXPERIMENT_LOCATION environment variable is not set.")

    run_timestamp = datetime.datetime.fromtimestamp(
        context.instance.get_run_stats(context.run_id).start_time, tz=datetime.UTC
    ).strftime("%Y%m%d_%H%M%S")

    if not sub_folder_name:
        try:
            sub_folder_name = next(iter(context.assets_def.group_names_by_key.values()))
        except StopIteration:
            raise ValueError(
                "No subfolder_name given and no group name found in the assets definition. "
                "Please provide a valid sub_folder_name."
            )
    base_experiment_path = os.path.join(experiment_location, sub_folder_name)
    os.makedirs(base_experiment_path, exist_ok=True)

    if model_name:
        sanitized_model_name = model_name.strip().replace(" ", "_")
        sanitized_model_name = "".join(
            c for c in sanitized_model_name if c.isalnum() or c in ["_", "-"]
        ).rstrip()
        run_output_dirname = f"{sanitized_model_name}_{run_timestamp}"
    else:
        matching_dirs = []
        for cur_dir in os.listdir(base_experiment_path):
            if run_timestamp in cur_dir:
                matching_dirs.append(cur_dir)

        if len(matching_dirs) == 1:
            run_output_dirname = matching_dirs[0]
        elif len(matching_dirs) == 0:
            raise ValueError(
                f"No output directory found matching timestamp '{run_timestamp}' "
                f"in '{base_experiment_path}'. Cannot determine output directory without model "
                f"name."
            )
        else:  # len(matching_dirs) > 1
            raise ValueError(
                f"Multiple output directories found matching timestamp '{run_timestamp}' "
                f"in '{base_experiment_path}'. Cannot determine output directory without model "
                f"name."
            )

    run_output_dir = os.path.join(base_experiment_path, run_output_dirname)
    os.makedirs(run_output_dir, exist_ok=True)
    return run_output_dir


def get_tags(
    context: AssetExecutionContext | OpExecutionContext, run_config: dict[str, Any]
) -> dict:
    """
    Extracts tags from the Dagster execution context.

    Args:
        context (AssetExecutionContext|OpExecutionContext): The Dagster execution context.
        run_config (dict[str, Any]): Dagster run configuration.

    Returns:
        dict: A dictionary of tags.
    """
    run = context.dagster_run
    # get all dagster tags
    tags = run.tags if run else {}
    # remove all obsolete tags starting with a .
    tags = {key: value for key, value in tags.items() if not key.startswith(".")}
    # add a user tag if not present
    if "user" not in tags and "User" not in tags:
        tags["user"] = getpass.getuser()

    tags["code_version"] = get_code_version()
    tags["dagster_run_id"] = run.run_id
    tags["dagster_job_name"] = run.job_name

    try:
        if "emat_input_storage" in run_config["resources"]:
            tags["sensor_id"] = run_config["resources"]["emat_input_storage"]["config"]["sensor_id"]
            tags["experiment_id"] = run_config["resources"]["emat_input_storage"]["config"][
                "experiment_id"
            ]
        if "dataset_storage" in run_config["resources"]:
            tags["dataset_name"] = run_config["ops"]["backbone_get_datasets_metadata"]["config"][
                "name"
            ]
            tags["dataset_version"] = run_config["ops"]["backbone_get_datasets_metadata"]["config"][
                "version"
            ]
    except KeyError as e:
        context.log.warning(
            f"Data tags could not be found in run config. Skipping data tags. "
            f"Received KeyError: {e}."
        )

    return tags


def get_experiment_name(dagster_job_name: str) -> str:
    """
    Maps the correct mlflow experiment name based on the dagster run name.

    Args:
        dagster_job_name (str): The Dagster run name.

    Returns:
        str: The experiment name.
    """
    if "autocalibration" in dagster_job_name:
        experiment_name = "autocalibration"
    elif "fingerprint" in dagster_job_name:
        experiment_name = "fingerprint"
    elif "backbone" in dagster_job_name:
        experiment_name = "backbone"
    elif "exp" in dagster_job_name:
        experiment_name = "experimental"
    elif "flowfeature" in dagster_job_name:
        experiment_name = "flowfeature"
    else:
        experiment_name = "Default"

    return experiment_name
