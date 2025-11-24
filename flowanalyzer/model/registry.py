"""Module for registering models in MLflow Model Registry and adding descriptions to runs."""

from typing import Any, Optional

import mlflow

from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.fingerprint.abstractfingerprintmodel import AbstractFingerprintModel
from flowanalyzer.model.versionedmodel import VersionedModel


def register_fingerprintfitting_run(  # noqa: PLR0913
    jobname: str,
    dagster_run_id: str,
    mlflow_run_id: str,
    model_name: str,
    run_config: dict[str, Any],
    model: AbstractFingerprintModel,
):
    """Registers the model run in MLflow Model Registry.

    Args:
        jobname: Name of the job.
        dagster_run_id: The Dagster run ID.
        model_name: The name of the model to register.
        mlflow_run_id: The MLflow run ID.
        run_config: Configuration dictionary for the run.
        model: The model to register.
    """
    mlflow.register_model(
        model_uri=f"runs:/{mlflow_run_id}/model",
        name=model_name,
    )

    run_description = get_run_description(
        jobname=jobname,
        dagster_run_id=dagster_run_id,
        mlflow_run_id=mlflow_run_id,
        model=model,
        run_config=run_config,
    )

    # add description to run
    mlflow.end_run()
    mlflow.start_run(run_id=mlflow_run_id, description=run_description)

    # add description to registered model
    client = mlflow.MlflowClient()
    client.update_registered_model(
        name=model_name,
        description=run_description,
    )


def add_description_to_run(
    jobname: str,
    dagster_run_id: str,
    mlflow_run_id: str,
    model: VersionedModel,
    run_config: dict[str, str],
):
    """Adds a description to an existing registered model in MLflow.

    Args:
        run_id: The MLflow run ID of the model to update.
        jobname: Name of the job.
        model: The model instance.
        run_config: Configuration dictionary for the run.
    """

    description = get_run_description(
        jobname=jobname,
        dagster_run_id=dagster_run_id,
        mlflow_run_id=mlflow_run_id,
        model=model,
        run_config=run_config,
    )
    mlflow.end_run()
    mlflow.start_run(run_id=mlflow_run_id, description=description)


def get_run_description(
    jobname: str,
    dagster_run_id: str,
    mlflow_run_id: str,
    model: VersionedModel | AbstractFingerprintModel | AbstractAutoCalibrationModel,
    run_config: dict[str, str],
) -> str:
    """Generates a description for the model run.

    Args:
        context: Asset execution context.
        model: The model instance.
        run_config: Configuration dictionary for the run.
    Returns:
        A string description of the model run.
    """

    if "fingerprint" in jobname.lower():
        return get_fingerprint_run_description(
            jobname=jobname,
            dagster_run_id=dagster_run_id,
            mlflow_run_id=mlflow_run_id,
            model=model,
            run_config=run_config,
        )
    elif "backbone" in jobname.lower():
        return get_backbone_run_description(
            jobname=jobname,
            dagster_run_id=dagster_run_id,
            mlflow_run_id=mlflow_run_id,
            model=model,
            run_config=run_config,
        )
    elif "autocalibration" in jobname.lower():
        return get_autocalibration_run_description(
            jobname=jobname,
            dagster_run_id=dagster_run_id,
            mlflow_run_id=mlflow_run_id,
            model=model,
            run_config=run_config,
        )
    raise ValueError(f"Unknown job type: {jobname}")


def get_fingerprint_run_description(
    jobname: str,
    dagster_run_id: str,
    mlflow_run_id: str,
    model: AbstractFingerprintModel,
    run_config: Optional[dict[str, str]],
) -> str:
    """Generates a description for the fingerprint model run.

    Args:
        jobname: Name of the job.
        dagster_run_id: Dagster run ID.
        mlflow_run_id: MLflow run ID.
        model: The model instance.
        run_config: Configuration dictionary for the run.

    Returns:
        A string description of the model run.
    """

    description = f"Model of class {type(model).__name__}. \n"

    sensor_id = run_config["resources"]["input_storage"]["config"]["sensor_id"]
    experiment_id = run_config["resources"]["input_storage"]["config"]["experiment_id"]
    description += (
        f"Fitted using the job {jobname} to sensor {sensor_id} and experiment {experiment_id}. \n"
        f"Dagster run ID: {dagster_run_id}, MLflow run ID: {mlflow_run_id}. \n \n"
    )

    start_time = run_config["ops"]["get_sensor_files"]["config"].get("start_time", "N/A")
    stop_time = run_config["ops"]["get_sensor_files"]["config"].get("stop_time", "N/A")
    description += f"Fitted using data from {start_time} to {stop_time}. \n \n"
    description += "Bscan Configuration: \n"
    for key, value in run_config["resources"]["fp_preprocessing_config"]["config"].items():
        description += f"{key}: {value} \n"

    return description


def get_autocalibration_run_description(
    jobname: str,
    dagster_run_id: str,
    mlflow_run_id: str,
    model: AbstractAutoCalibrationModel,
    run_config: Optional[dict[str, str]],
) -> str:
    """Generates a description for the autocalibration model run.

    Args:
        jobname: Name of the job.
        dagster_run_id: Dagster run ID.
        mlflow_run_id: MLflow run ID.
        model: The model instance.
        run_config: Configuration dictionary for the run.

    Returns:
        A string description of the model run.
    """

    description = f"Model of class {type(model).__name__}. \n"
    description += f"Trained with job {jobname}. \n"
    description += f"Dagster run ID: {dagster_run_id}, MLflow run ID: {mlflow_run_id}. \n \n"

    sensor_id = run_config["resources"]["output_storage"]["config"]["sensor_id"]
    experiment_id = run_config["resources"]["output_storage"]["config"]["experiment_id"]
    description += f"Trained using data from sensor {sensor_id} and experiment {experiment_id}. \n"

    start_time = run_config["ops"]["ac_get_embedding_files"]["config"].get("start_time", "N/A")
    stop_time = run_config["ops"]["ac_get_embedding_files"]["config"].get("stop_time", "N/A")
    description += f"Trained using data from {start_time} to {stop_time}. \n \n"

    embedding_model_name = model.embedding_model_config["model_name"]
    embedding_model_run_id = model.embedding_model_config["run_id"]

    description += (
        f"Embeddings generated using model '{embedding_model_name}' "
        f"from run '{embedding_model_run_id}'. \n "
    )
    full_embeddings_flag = run_config["ops"]["ac_get_embedding_files"]["config"].get(
        "use_full_embeddings", True
    )
    if full_embeddings_flag:
        description += f"Using full embeddings: {full_embeddings_flag}. \n"
    else:
        description += f"Using postprocessed embeddings: {full_embeddings_flag}. \n"
    feature_flag = run_config["ops"]["ac_get_embedding_files"]["config"].get("use_features", False)
    if feature_flag:
        description += "Using human generated features in addition to embeddings. \n \n"
    else:
        description += "Not using human generated features. \n \n"

    description += "Model Configuration: \n"
    for key, value in run_config["ops"]["ac_model"]["config"].items():
        description += f"{key}: {value} \n"

    return description


def get_backbone_run_description(
    jobname: str,
    dagster_run_id: str,
    mlflow_run_id: str,
    model: VersionedModel,
    run_config: Optional[dict[str, str]],
) -> str:
    """Generates a description for the backbone model run.

    Args:
        jobname: Name of the job.
        dagster_run_id: Dagster run ID.
        mlflow_run_id: MLflow run ID.
        model: The model instance.
        run_config: Configuration dictionary for the run.

    Returns:
        A string description of the model run.
    """

    description = f"Model of class {type(model).__name__} trained with job {jobname}. \n"
    description += f"Dagster run ID: {dagster_run_id}, MLflow run ID: {mlflow_run_id}. \n \n"

    dataset = run_config["ops"]["backbone_get_datasets_metadata"]["config"]["name"]
    description += f"Trained using the dataset: {dataset}. \n"

    description += "Model Configuration: \n"
    for key, value in run_config["ops"]["backbone_trained_model"]["config"].items():
        description += f"{key}: {value} \n"

    return description
