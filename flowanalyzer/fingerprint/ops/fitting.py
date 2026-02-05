"""Ops for fingerprint model fitting pipeline.

This module contains op definitions for fitting fingerprint models, including:
- Saving preprocessing configurations
- Fitting normalization parameters
- Training fingerprint models
- Logging models to MLflow
"""

from torch.utils.data import DataLoader

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.automation.decorators import (
    with_mlflow_config_saving,
    with_mlflow_parameter_saving,
)
from flowanalyzer.automation.hooks import (
    failure_hook_cleanup_job_run_folder,
)
from flowanalyzer.data.configs import (
    CleaningConfig,
    LoadMeasurementsConfig,
    SamplingConfig,
)
from flowanalyzer.data.sensor.bscan import BscanSampler, RawBscanDataset, collate_skip_none
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig, ModelConfig, ModelLoggingConfig
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches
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
from flowanalyzer.utils.ioutils import check_batch_size_for_bscan
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


class InconsistentConfigurationError(Exception):
    """Exception raised when there is an inconsistency in configuration."""

    pass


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
        Loaded BaseAutoEncoder model, or None if model not found.

    Raises:
        ValueError: If sensor/experiment ID mismatch during inference.
    """
    if not context.resources.set_configuration:
        fingerprint_model = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )

        # Validate sensor/experiment IDs for inference jobs
        if context.job_def.name == Jobnames.fingerprint_inference:
            run_config = get_run_config(context)
            check_sensorid_and_experimentid(
                run_config=run_config, model_name=fingerprint_model.registered_name
            )

        if fingerprint_model is None:
            context.log.error(f"No module found for model {config.registered_model_name} ")

        return fingerprint_model

    return None


@op(
    required_resource_keys={"fp_preprocessing_config", "mlflow_resource"},
    out={
        "loading_config": Out(),
        "cleaning_config": Out(),
        "sampling_config": Out(),
    },
)
@with_mlflow_config_saving
def save_fitting_configs_op(
    context: OpExecutionContext,
    fp_model: BaseAutoEncoder,
) -> tuple[LoadMeasurementsConfig, CleaningConfig, SamplingConfig]:
    """Save the fitting configs used for preprocessing.

    Attempts to load preprocessing configurations from the base model's MLflow run.
    If not found, falls back to the preprocessing config from resources.

    Args:
        context: Dagster op execution context providing resources and logging.
        fp_model: The base fingerprint model containing run_id for config loading.

    Returns:
        Tuple containing:
            - LoadMeasurementsConfig: Configuration for loading measurements
            - CleaningConfig: Configuration for cleaning sensor data
            - SamplingConfig: Configuration for sampling sensor data
    """
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config

    # Try to load cleaning config from model run, fallback to preprocessing config
    try:
        cleaning_config = load_config_from_run(
            config_class=CleaningConfig,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )
    except FileNotFoundError:
        context.log.info(
            "CleaningConfig not found in model run artifacts. Using preprocessing config settings."
        )
        cleaning_config = preprocessing_config.get_cleaning_config()

    # Try to load sampling config from model run, fallback to preprocessing config
    try:
        sampling_config = load_config_from_run(
            config_class=SamplingConfig,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )
    except FileNotFoundError:
        context.log.info(
            "SamplingConfig not found in model run artifacts. Using preprocessing config settings."
        )
        sampling_config = preprocessing_config.get_sampling_config()

    # Try to load measurements config from model run, fallback to preprocessing config
    try:
        load_measurements_config = load_config_from_run(
            config_class=LoadMeasurementsConfig,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )
    except FileNotFoundError:
        context.log.info(
            "LoadMeasurementsConfig not found in model run artifacts. "
            "Using preprocessing config settings."
        )
        load_measurements_config = preprocessing_config.get_load_measurements_config()

    return (
        Output(load_measurements_config, output_name="loading_config"),
        Output(cleaning_config, output_name="cleaning_config"),
        Output(sampling_config, output_name="sampling_config"),
    )


@op(
    required_resource_keys={"output_storage", "fp_preprocessing_config", "mlflow_resource"},
    hooks={failure_hook_cleanup_job_run_folder},
)
@with_mlflow_parameter_saving
def fit_normalization_parameters_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder | None,
    loading_config: LoadMeasurementsConfig,
    cleaning_config: CleaningConfig,
    sampling_config: SamplingConfig,
) -> BscanNormalizationParams:
    """Fit normalization parameters to preprocessed sensor data.

    Creates a data loader from sensor files and fits normalization parameters
    using batched preprocessing (cleaning and sampling). Attempts to load
    existing normalization parameters from the base model's MLflow run.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to process.
        fp_model: Base fingerprint model (may contain existing normalization params).
        loading_config: Configuration for loading measurements from sensor files.
        cleaning_config: Configuration for cleaning sensor data.
        sampling_config: Configuration for sampling sensor data.

    Returns:
        Fitted BscanNormalizationParams with mean, max, and std values.

    Raises:
        InconsistentConfigurationError: If loaded normalization metric doesn't match config.
    """
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config

    # Check and adjust batch size based on sensor files
    batch_size = check_batch_size_for_bscan(
        sensor_files=sensor_files,
        measurements_to_load=preprocessing_config.measurements_to_load,
        batch_size_in=preprocessing_config.batch_size,
        logger=context.log,
        cleaned=False,
    )

    # Initialize normalization parameters
    normalization_parameters = BscanNormalizationParams(
        metric=preprocessing_config.normalization_metric,
    )

    # Try to load existing normalization parameters if reset is not requested
    if not preprocessing_config.reset_parameters:
        try:
            normalization_parameters = load_parameters_from_run(
                run_id=fp_model.run_id,
                parameters_class=BscanNormalizationParams,
                subdir="",
                logger=context.log,
            )
            if normalization_parameters.metric != preprocessing_config.normalization_metric:
                raise InconsistentConfigurationError(
                    f"Normalization metric '{normalization_parameters.metric}' in loaded model "
                    f"does not match preprocessing configuration "
                    f"'metric = {preprocessing_config.normalization_metric}'."
                )
        except FileNotFoundError:
            context.log.info(
                "Normalization parameters not found in model run artifacts. "
                "Fitting new normalization parameters."
            )
            normalization_parameters = BscanNormalizationParams(
                metric=preprocessing_config.normalization_metric
            )

    # Create dataset and data loader
    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=loading_config.measurements_to_load,
        logger=context.log,
    )
    sampler = BscanSampler(
        dataset=dataset,
        fraction=preprocessing_config.sampling_fraction,
    )
    data_loader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_skip_none,
    )

    # Fit normalization parameters in batches
    normalization_parameters = fit_normalization_in_batches(
        data_loader=data_loader,
        cleaning_dict=cleaning_config.model_dump(),
        sampling_dict=sampling_config.model_dump(),
        logger=context.log,
        normalization_parameters=normalization_parameters,
    )

    return normalization_parameters


@op(required_resource_keys={"mlflow_resource"})
def train_fingerprint_model_op(
    context: OpExecutionContext,
    fp_model: BaseAutoEncoder,
) -> BaseAutoEncoder:
    """Train the fingerprint model.

    This is a placeholder op that wraps the model training logic.
    The actual training is triggered by the model's train() method.

    Args:
        context: Dagster op execution context providing resources and logging.
        fp_model: The fingerprint model to train.

    Returns:
        The trained fingerprint model.
    """
    context.log.info(f"Training fingerprint model: {fp_model.name}")

    # Model training happens through the fp_model asset's set_configuration logic
    # This op simply passes the model through after any training is completed

    return fp_model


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
