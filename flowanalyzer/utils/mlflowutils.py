"""Utility functions for mlflow based model versioning"""

import difflib
from typing import Optional

import mlflow
from mlflow.entities import Run

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage


def get_model_run(
    run_id: Optional[str] = None,
    model_name: Optional[str] = None,
    version: Optional[int] = 0,
    alias: Optional[str] = "",
) -> Run:
    """
    Retrieves the MLflow run for the given parameters.

    Args:
        run_id (str): ID of the MLflow run
        model_name (str): Name of the model
        version (int): Version of the model with model_name
        alias (str): Alias of the model version with model_name
    """
    if run_id is not None:
        return mlflow.get_run(run_id=run_id)
    elif (version > 0 or alias) and model_name is not None:
        return get_run_from_registered_model(model_name=model_name, version=version, alias=alias)
    else:
        raise ValueError("Either a valid run_id or a model_name and version have to be given")


def get_model_version(
    model_name: str,
    version: Optional[int] = None,
    alias: Optional[str] = None,
):
    """Retrieves the run associated with a registered model.

    Args:
        model_name: Name of the registered model.
        version: Version of the registered model.
        alias: Alias of the registered model version.

    Returns:
        mlflow.entities.Run: The MLflow run associated with the registered model.
    """

    client = mlflow.tracking.MlflowClient()
    if alias:
        try:
            return client.get_model_version_by_alias(model_name, alias)
        except Exception as e:
            print(f"Error retrieving model version by alias: {e}")
            return client.get_model_version(model_name, str(version))
    else:
        return client.get_model_version(model_name, str(version))


def get_run_from_registered_model(
    model_name: str,
    version: Optional[int] = None,
    alias: Optional[str] = None,
) -> Run:
    """Retrieves the run associated with a registered model.

    Args:
        model_name: Name of the registered model.
        version: Version of the registered model.
        alias: Alias of the registered model version.

    Returns:
        mlflow.entities.Run: The MLflow run associated with the registered model.
    """
    model_version = get_model_version(model_name=model_name, version=version, alias=alias)
    run_id = model_version.run_id
    return mlflow.get_run(run_id)


def get_run_artifact_storage(run_id: str) -> DataStorage:
    """Retrieves the artifact storage for a specific MLflow run.

    Args:
        run_id: ID of the MLflow run.

    Returns:
        DataStorage: Datastorage pointing to the artifact storage for the run.
    """
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    artifact_uri = run.info.artifact_uri
    return create_data_storage(artifact_uri)


def convert_str_to_type(value: str):
    """Converts a string value to its appropriate type (bool, int, or str)."""
    lowered = value.strip().lower()
    if lowered in {"true", "false"}:
        return lowered == "true"

    # Try integer
    try:
        return int(value)
    except ValueError:
        pass

    # Fall back to string
    return value


def clean_artifact_path(artifact_path: str) -> str:
    """Cleans the given artifact_path for correct use in mlflow

    Args:
        artifact_path (str): Path to an artifact within a run

    Returns:
        str: Cleaned artifact path
    """
    artifact_path = artifact_path.replace("\\", "/").strip("/")
    return artifact_path


def find_best_match(search_string: str, string_list: list[str]):
    """
    Finds the best match for a given search string in a list of strings.

    Args:
        search_string (str): String to search in given list
        string_list (list[str]): List of strings to search the best match of the given string in
    """
    matches = difflib.get_close_matches(search_string, string_list, n=1, cutoff=0.0)
    return matches[0] if matches else search_string


def str_to_bool(value: str | bool) -> bool:
    """Converts a string representation of truth to a boolean value.

    Args:
        value: boolean string to convert or boolean value to pass through

    Raises:
        ValueError: If string is not in true and false sets
    """

    if isinstance(value, bool):
        return value

    if not isinstance(value, str):
        raise ValueError(f"Expected str or bool, got {type(value)}")

    true_set = {"true", "1", "yes", "y", "t"}
    false_set = {"false", "0", "no", "n", "f"}
    s = value.strip().lower()
    if s in true_set:
        return True
    elif s in false_set:
        return False
    else:
        raise ValueError(f"Cannot convert '{value}' to bool.")


def set_run_name(run: mlflow.ActiveRun):
    """
    Sets the run name for the given MLflow run to the run_id, which is also used
    within the model storage for tracking and versioning.

    Args:
        run (mlflow.ActiveRun): The currently active MLflow run to set the name for.
    """
    run_name = run.info.run_id
    mlflow.set_tag("mlflow.runName", run_name)


def get_mlflow_run_name(dagster_job_name: str, dagster_run_id: str) -> str:
    """
    Generates a run name for MLflow based on the Dagster job name and run ID.
    The run name is generated from a short version of the dagster run ID and
    formatted as "{dagster_job_name}_{short_dagster_run_id}".

    Args:
        dagster_job_name (str): The name of the Dagster job.
        dagster_run_id (str): The ID of the Dagster run.

    Returns:
        str: A formatted run name for MLflow.
    """
    dagster_run_id_short = dagster_run_id.split("-")[0]
    return f"{dagster_job_name}_{dagster_run_id_short}"


def set_mlflow_run_name(
    dagster_job_name: str,
    dagster_run_id: str,
):
    """
    Sets the run name for the current MLflow run based on the Dagster job name and run ID.

    Args:
        dagster_job_name (str): The name of the Dagster job.
        dagster_run_id (str): The ID of the Dagster run.
    """
    run_name = get_mlflow_run_name(dagster_job_name, dagster_run_id)
    mlflow.set_tag("mlflow.runName", run_name)
