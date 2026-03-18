"""Module for utility functions for Dagster ops and jobs."""

import getpass
from typing import Any

from dagster import OpExecutionContext
from flowanalyzer.utils.coderversion import get_code_version


def get_run_config_from_schema(context: OpExecutionContext) -> dict:
    """
    Retrieves the run configuration from the Dagster execution context's job definition schema.
    Args:
        context (OpExecutionContext): The Dagster execution context.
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


def get_run_config(context: OpExecutionContext) -> dict:
    """
    Retrieves the run configuration from the Dagster execution context.

    Args:
        context (OpExecutionContext): The Dagster execution context.
    Returns:
        dict: The run configuration dictionary.
    """
    run = context.dagster_run
    run_config = run.run_config if run else {}
    if not run_config:
        run_config = get_run_config_from_schema(context)
    return run_config


def get_tags(context: OpExecutionContext, run_config: dict[str, Any]) -> dict:
    """
    Extracts tags from the Dagster execution context.

    Args:
        context (OpExecutionContext): The Dagster execution context.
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
