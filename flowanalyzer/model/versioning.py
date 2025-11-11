"""Functions for logging models and related information to MLflow."""

from contextlib import contextmanager
from typing import Any

import mlflow
import pandas as pd
from dagster import AssetExecutionContext

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile


@contextmanager  # TODO: why context manager?
def log_abstract_model(model, run_id: str, tags: dict[str, str]):
    """Logs the model to MLflow. This is the standard logging which should be extended for
    special needs of the model

    Args:
        model: The model to log. Must be an instance of AbstractModel.
        run_id: The MLflow run ID to log the model under.
        tags: Dictionary of tags to log.
    """
    params = model.to_params_dict()
    params["base_run_id"] = model.run_id
    model.run_id = run_id

    mlflow.set_tags(tags)
    mlflow.set_tag("mlflow.source.name", tags["code_version"])
    mlflow.log_params(params)
    mlflow.set_experiment_tags(tags)
    model.log_model_specifics()


def log_model_to_eval_run(model_run_id: str):
    """Links the evaluation run to the model run in MLflow by logging url and run_id to the
        evaluation run.
    Args:
        model_run_id: The MLflow run ID of the model being evaluated.
    """

    mlflow_tracking_uri = mlflow.get_tracking_uri()

    active_run = mlflow.active_run()

    experiment_id = active_run.info.experiment_id

    model_run_url = f"{mlflow_tracking_uri}/#/experiments/{experiment_id}/runs/{model_run_id}"

    mlflow.set_tag("model_run_id", model_run_id)
    mlflow.log_param("model_run_url", model_run_url)


def log_eval_run_to_model(model_run_id: str):
    """Links the model run to the evaluation run in MLflow by logging url and run_id to the
        model run.
    Args:
        model_run_id: The MLflow run ID of the model being evaluated.
    """
    active_run = mlflow.active_run()
    eval_run_id = active_run.info.run_id
    mlflow_tracking_uri = mlflow.get_tracking_uri()
    mlflow.end_run()

    model_run = mlflow.get_run(run_id=model_run_id)
    experiment_id = model_run.info.experiment_id
    eval_run_url = f"{mlflow_tracking_uri}/#/experiments/{experiment_id}/runs/{eval_run_id}"

    mlflow.start_run(run_id=model_run_id)
    evaluation_runs = [
        param_key
        for param_key in model_run.data.params.keys()
        if param_key.startswith("evaluation_run_id_")
    ]
    mlflow.log_param(f"evaluation_run_id_{len(evaluation_runs) + 1}", eval_run_id)
    mlflow.log_param(f"evaluation_run_url_{len(evaluation_runs) + 1}", eval_run_url)
    mlflow.end_run()
    mlflow.start_run(run_id=eval_run_id)


def log_dagster_run(  # TODO: is this needed or already in dagster-mlflow?
    context: AssetExecutionContext,
):
    """
    Logs the Dagster run information to MLflow.

    Args:
        context (AssetExecutionContext): Dagster asset execution context.
    """

    mlflow.log_params(
        {
            "dagster_run_id": context.run_id,
            "dagster_job_name": context.job_name,
        }
    )

    mlflow.log_dict(dictionary=dict(context.run_config), artifact_file="run_config.yaml")


def log_sensor_data(
    # TODO: add input list to log model input
    input_list: list[BScan] | list[Embedding] | list[EmatSensorDataFile],
    name: str = "input_files",
):
    """
    Logs the input BScans or Embeddings to MLflow during a training run in a
    tabular form.

    Args:
        input_list: List of BScan objects or Embedding objects to log.
        name: Name for the logged input.
    """

    # Handle both BScan and Embedding objects
    if not input_list:
        return  # Early return for an empty list

    # Check the type of the first object to determine how to process the list
    first_object = input_list[0]

    if isinstance(first_object, BScan):
        # Process BScan objects (original logic)
        df = pd.DataFrame([bscan.to_dict() for bscan in input_list])
        df_reduced = (
            df.groupby("filepath")
            .agg(
                storage_base_path=("storage_base_path", "first"),
                filename=("filename", "first"),
                number_BScans=("filepath", "count"),
                start_timestamp=("timestamp", "min"),
                end_timestamp=("timestamp", "max"),
                measurement_names=("measurement_names", "first"),
            )
            .reset_index()
        )
    if isinstance(first_object, EmatSensorDataFile):
        df = pd.DataFrame([file.to_dict() for file in input_list])
        df_reduced = (
            df.groupby("filepath")
            .agg(
                storage_base_path=("storage_base_path", "first"),
                filename=("filename", "first"),
                start_timestamp=("timestamp", "min"),
                end_timestamp=("timestamp", "max"),
            )
            .reset_index()
        )
    elif isinstance(first_object, Embedding):
        # Process Embedding objects
        df = pd.DataFrame([embedding.to_dict() for embedding in input_list])
        # Embeddings might have different aggregation logic
        df_reduced = (
            df.groupby("filepath")
            .agg(
                storage_base_path=("storage_base_path", "first"),
                filename=("filename", "first"),
                number_embeddings=("filepath", "count"),
                start_timestamp=("timestamp", "min"),
                end_timestamp=("timestamp", "max"),
            )
            .reset_index()
        )
    else:
        raise TypeError(
            f"Unsupported object type: {type(first_object)}. Expected BScan or Embedding objects."
        )

    # Remove 'timestamp' column if present.
    if "timestamp" in df_reduced.columns:
        df_reduced = df_reduced.drop(columns=["timestamp"])

    mlflow.log_input(mlflow.data.from_pandas(df_reduced, name=name))
    mlflow.log_table(df_reduced, artifact_file=f"input_datasets/{name}.json")


def ensure_converter_backwards_compatibility(params: dict[str, Any]) -> dict[str, Any]:
    """Ensures backwards compatibility for converter models by checking and updating
    parameter names and types.
    Args:
        params (dict): Dictionary of parameters to check and update.
    Returns:
        dict: Updated dictionary of parameters.
    """
    if "in_channels" in params:
        params["input_channels"] = params.pop("in_channels")
    if "out_channels" in params:
        params["output_channels"] = params.pop("out_channels")
    if "latent_dim" in params:
        params["embedding_size"] = params.pop("latent_dim")
    if "h" in params:
        params["image_heights"] = params.pop("h")
    elif "h_encoder" in params:
        params["image_heights"] = params.pop("h_encoder")
    if "w" in params:
        params["image_widths"] = params.pop("w")
    elif "w_encoder" in params:
        params["image_widths"] = params.pop("w_encoder")
    # check if decoder class should be instantiated
    if "output_size" not in params and "image_heights" in params and "image_widths" in params:
        if "input_size" in params:
            params["output_size"] = params["input_size"]
        else:
            params["output_size"] = (params["image_heights"][0], params["image_widths"][0])
    return params
