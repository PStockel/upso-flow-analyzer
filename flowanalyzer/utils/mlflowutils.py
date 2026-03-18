"""Utility functions for mlflow based model versioning"""

import difflib
import logging
from os import environ

import mlflow
import yaml
from dagster_mlflow.resources import MlflowMeta
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from dagster import InitResourceContext, OpExecutionContext
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from flowanalyzer.utils.storeutils import load_from_yaml


def get_measurement_names_from_embedding_model_run_id(embedding_model_run_id: str) -> list[str]:
    """Get the measurement names corresponding to the embedding dimensions from the embedding
        model's MLflow run.
    Args:
        embedding_model_run_id: The MLflow run ID of the embedding model.
    Returns:
        list[str]: List of measurement names corresponding to the embedding dimensions.
    """

    run_id = embedding_model_run_id

    # Artifact URI in format runs:/<run_id>/<relative_path>
    artifact_uri = f"runs:/{run_id}/run_config.yaml"
    config_text = mlflow.artifacts.load_text(artifact_uri)
    config = yaml.safe_load(config_text)
    measurement_names = config["resources"]["fp_preprocessing_config"]["config"][
        "measurements_to_load"
    ]

    ffp_fitting_run = mlflow.get_run(run_id)  # gibt mlflow.entities.Run zurück
    fingerprint_model_name: str = ffp_fitting_run.data.params["model_class"]
    if "pretrained" not in fingerprint_model_name.lower():
        measurement_names = ["combined_measurements"]

    return measurement_names


def get_model_run(
    run_id: str | None = None,
    model_name: str | None = None,
    version: int = 0,
    alias: str = "",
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


def get_mlflow_run_id_from_context(context: OpExecutionContext) -> str:
    """Return the run_id from the Dagster context or current run as fallback.

    Supports op execution contexts. When mlflow_run_id is not
    available on the mlflow_resource, falls back to the active MLflow run.

    Args:
        context: Dagster OpExecutionContext.

    Returns:
        Run ID of current MLFlow run.
    """
    run_id = context.resources.mlflow_resource.mlflow_run_id
    if run_id:
        return run_id
    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("No MLflow run ID available: resource has no run_id and no active run.")
    return active_run.info.run_id


def get_model_version(
    model_name: str,
    version: int | None = None,
    alias: str | None = None,
) -> ModelVersion:
    """Retrieves a registered model version by alias (preferred) or explicit version number.

    If both alias and version are provided, alias is attempted first with
    version as a fallback.

    Args:
        model_name: Name of the registered model.
        version: Version number of the registered model.
        alias: Alias of the registered model version.

    Returns:
        mlflow.entities.model_registry.ModelVersion: The model version entity.

    Raises:
        ValueError: If neither version nor alias is provided, or if alias
            lookup fails and no fallback version was given.
    """
    if version is None and not alias:
        raise ValueError("At least one of 'version' or 'alias' must be provided.")

    client = mlflow.tracking.MlflowClient()

    if alias:
        try:
            return client.get_model_version_by_alias(name=model_name, alias=alias)
        except MlflowException as error:
            if version is None:
                raise ValueError(
                    f"Alias '{alias}' lookup failed for model '{model_name}' "
                    "and no fallback version was provided."
                ) from error
            logging.warning(
                "Alias '%s' lookup failed for model '%s', falling back to version %s: %s",
                alias,
                model_name,
                version,
                error,
            )

    return client.get_model_version(name=model_name, version=str(version))


def get_run_from_registered_model(
    model_name: str,
    version: int | None = None,
    alias: str | None = None,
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


def get_mlflow_run_name(dagster_job_name: str, mlflow_run_id: str) -> str:
    """
    Generates a run name for MLflow based on the Dagster job name and MLflow run ID.
    The run name is generated from a short version of the MLflow run ID and
    formatted as "{dagster_job_name}_{short_mlflow_run_id}".

    Args:
        dagster_job_name (str): The name of the Dagster job.
        mlflow_run_id (str): The ID of the MLflow run.

    Returns:
        str: A formatted run name for MLflow.
    """
    mlflow_run_id_short = mlflow_run_id[:10]
    return f"{dagster_job_name}_{mlflow_run_id_short}"


def set_mlflow_run_name(
    dagster_job_name: str,
):
    """
    Sets the run name for the current MLflow run based on the Dagster job name and run ID.

    Args:
        dagster_job_name (str): The name of the Dagster job.
    """
    active_run = mlflow.active_run()
    if active_run is None:
        raise RuntimeError("Cannot set MLflow run name: no active run.")
    mlflow_run_id = active_run.info.run_id
    run_name = get_mlflow_run_name(dagster_job_name=dagster_job_name, mlflow_run_id=mlflow_run_id)
    mlflow.set_tag("mlflow.runName", run_name)


class ConfiguredDagsterMlflow(metaclass=MlflowMeta):
    """Class for setting up an mlflow resource with configuration within a dagster run.
    The class is similar to the Mlflow class implementation from dagster-mlflow (0.27.11)
    but does not automatically start a run on initialization. This class should be used for Dagster
    runs requiring a mlflow_resource for loading models/artifacts
    but do not need to start a new mlflow run."""

    def __init__(self, context: InitResourceContext):
        """Configure the mlflow resource on initalization using dagster context

        Args:
            context (InitResourceContext): Dagster init resource context
        """
        # Context associated attributes
        self.log = context.log
        self.run_name = context.dagster_run.job_name
        self.dagster_run_id = context.run_id

        # resource config attributes
        resource_config = context.resource_config
        self.tracking_uri = resource_config.get("mlflow_tracking_uri")
        if self.tracking_uri:
            mlflow.set_tracking_uri(self.tracking_uri)
        self.parent_run_id = resource_config.get("parent_run_id")
        self.mlflow_run_id = resource_config.get("mlflow_run_id")
        self.experiment_name = resource_config["experiment_name"]
        self.env_tags_to_log = resource_config.get("env_to_tag") or []
        self.extra_tags = resource_config.get("extra_tags")

        # Update env variables if any are given
        self.env_vars = resource_config.get("env", {})
        if self.env_vars:
            environ.update(self.env_vars)

        # If the experiment exists then the set won't do anything
        mlflow.set_experiment(self.experiment_name)
        self.experiment = mlflow.get_experiment_by_name(self.experiment_name)

        # Get the client object
        self.tracking_client = mlflow.tracking.MlflowClient()


def get_run_config_from_model(
    run_id: str | None = None,
    model_name: str | None = None,
    version: int = 0,
    alias: str = "",
    config_path: str = "run_config.yaml",
) -> dict:
    """
    Retrieves the run configuration from the MLflow model's artifact storage. Requires either
    a run_id or a model_name with version or alias to identify the model.
    Args:
        run_id (str): ID of the MLflow run
        model_name (str): Name of the model
        version (int): Version of the model with model_name
        alias (str): Alias of the model version with model_name
        config_path (str): Path to the configuration file within the model's artifact storage

    Returns:
        dict: The run configuration dictionary.
    """
    run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)
    run_id = run.info.run_id
    data_storage = get_run_artifact_storage(run_id=run_id)
    run_config = load_from_yaml(data_storage=data_storage, config_path=config_path)

    return run_config
