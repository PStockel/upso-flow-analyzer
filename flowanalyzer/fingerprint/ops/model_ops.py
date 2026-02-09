"""Ops for fingerprint model loading and logging.

This module contains ops for managing fingerprint models in MLflow, including:
- Loading models from MLflow registry (run_id, version, or alias)
- Logging models to MLflow with metadata and artifacts
- Model registration in MLflow Model Registry
"""

from dagster import OpExecutionContext, op
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import ModelConfig, ModelLoggingConfig
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.registry import register_fingerprintfitting_run
from flowanalyzer.model.utils import (
    check_sensorid_and_experimentid,
    get_model_from_class,
    set_model_name_tag,
)
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run_config,
    log_sensor_data,
)
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.filenames import Jobnames


@op(required_resource_keys={"mlflow_resource", "set_configuration"})
def load_fingerprint_model_op(
    context: OpExecutionContext,
    config: ModelConfig,
) -> BaseAutoEncoder | None:
    """Load fingerprint model from MLflow.

    Loads a fingerprint model either from a specific run_id, registered model version,
    or registered model alias. When not in set_configuration mode and for inference
    jobs, validates that sensor and experiment IDs match.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Model configuration with run_id, registered_model_name, version, or alias.

    Returns:
        Loaded BaseAutoEncoder model, or None if in set_configuration mode.

    Raises:
        ValueError: If sensor/experiment ID mismatch during inference.

    Note:
        When set_configuration=True, this op skips loading to avoid unnecessary work
        during configuration-only runs (used for saving sensor configs).
    """
    if context.resources.set_configuration:
        context.log.info("Skipping fp model loading (configuration mode)")
        return None

    fingerprint_model = get_model_from_class(
        model_name=config.registered_model_name,
        run_id=config.run_id,
        version=config.version,
        alias=config.alias,
    )

    # Validate sensor/experiment IDs for inference jobs
    if context.job_def.name == Jobnames.fingerprint_inference_ops:
        run_config = get_run_config(context)
        check_sensorid_and_experimentid(
            run_config=run_config, model_name=fingerprint_model.registered_name
        )

    if fingerprint_model is None:
        context.log.error(f"No module found for model {config.registered_model_name}")

    return fingerprint_model


@op(required_resource_keys={"mlflow_resource"})
def log_fingerprint_model_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder,
    config: ModelLoggingConfig,
) -> str:
    """Log the fingerprint model to MLflow.

    Logs the model, tags, parameters, and sensor data to MLflow.
    Optionally registers the model in MLflow Model Registry.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of sensor files used for training (logged as artifact).
        fp_model: The trained fingerprint model to log.
        config: Configuration for model logging (includes registration flag).

    Returns:
        MLflow run ID where the model was logged.
    """
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id

    # Get run configuration and tags
    run_config = get_run_config(context)

    # Log model with tags
    log_abstract_model(
        model=fp_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    # Set model name tag
    model_name = set_model_name_tag(
        job_name=context.job_def.name,
        model=fp_model,
        job_config=run_config,
        logger=context.log,
    )

    # Log run config and sensor data
    log_dagster_run_config(config=run_config)
    log_sensor_data(input_list=sensor_files)

    # Log the model itself
    fp_model.log_model()

    # Register model if requested
    if model_name and config.register_model:
        register_fingerprintfitting_run(
            jobname=context.job_def.name,
            dagster_run_id=context.dagster_run.run_id,
            mlflow_run_id=mlflow_run_id,
            model_name=model_name,
            run_config=run_config,
            model=fp_model,
        )

    return mlflow_run_id
