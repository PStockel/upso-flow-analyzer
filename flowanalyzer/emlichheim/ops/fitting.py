"""Ops for fitting Emlichheim noise cleaning models."""

from dagster._core.errors import DagsterInvalidPropertyError

from dagster import OpExecutionContext, op
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.emlichheim.core.doppler_evaluation import (
    check_batch_size_doppler_data,
    get_nco_frequency,
    read_doppler_signals_from_hdf5,
)
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel
from flowanalyzer.model.registry import add_description_to_run
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags


@op(required_resource_keys={"set_configuration"})
def fit_noise_cleaning_model_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
) -> EmlichheimNoiseCleaningModel | None:
    """Fit Emlichheim noise cleaning transfer function model.

    This op fits a noise cleaning model for Emlichheim doppler extraction by
    collecting doppler states from sensor files and training the transfer function.
    Memory constraints may limit the number of files processed.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to process for fitting.

    Returns:
        Fitted EmlichheimNoiseCleaningModel, or None if in configuration mode.

    Note:
        When set_configuration=True, this op returns None since the job is being
        run only to save the sensor configuration, not to fit the model.
        The op may process fewer files than provided if memory constraints are detected.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping noise cleaning model fitting (configuration mode)")
        return None

    nco_frequency = get_nco_frequency(sensor_files[0])

    noise_cleaning_model: EmlichheimNoiseCleaningModel = get_model_from_class(
        model_name="ex-emlichheimnoisecleaning",
        nco_frequency=nco_frequency,
        logger=context.log,
    )

    doppler_states_all_files = []

    max_file_num = check_batch_size_doppler_data(
        sensor_files=sensor_files,
        batch_size_in=len(sensor_files),
        logger=context.log,
    )

    context.log.info(f"Processing {max_file_num} files for transfer function fitting.")

    if max_file_num < len(sensor_files):
        context.log.warning(
            f"Processing only first {max_file_num} files out of {len(sensor_files)} "
            "to limit memory consumption during fitting."
        )

    for sensor_file in sensor_files[:max_file_num]:
        doppler_states_all_files.extend(
            read_doppler_signals_from_hdf5(
                sensor_file=sensor_file, swap_sensors=True, logger=context.log
            )
        )

    noise_cleaning_model.fit(doppler_states=doppler_states_all_files)

    return noise_cleaning_model


@op(required_resource_keys={"mlflow_resource", "set_configuration"})
def log_noise_cleaning_model_op(
    context: OpExecutionContext,
    model: EmlichheimNoiseCleaningModel | None,
) -> None:
    """Log fitted Emlichheim noise cleaning model to MLflow.

    This op logs the fitted noise cleaning model, run configuration, and metadata
    to MLflow for tracking and future reference. It handles the complete logging
    workflow including tags, model artifacts, and run descriptions.

    Args:
        context: Dagster op execution context providing resources and logging.
        model: Fitted EmlichheimNoiseCleaningModel to log, or None if in config mode.

    Note:
        When set_configuration=True, this op returns early without logging.
        The op handles cases where context.job_name is unavailable (e.g., during
        direct op invocation in tests) by using an empty string as fallback.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping model logging (configuration mode)")
        return

    try:
        job_name = context.job_name
    except DagsterInvalidPropertyError:
        job_name = ""

    dagster_run_id = context.dagster_run.run_id
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id
    run_config = get_run_config(context)

    log_dagster_run_config(config=run_config)

    set_model_name_tag(
        job_name=job_name,
        model=model,
        job_config=run_config,
        logger=context.log,
    )

    log_abstract_model(
        model=model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    add_description_to_run(
        jobname=job_name,
        dagster_run_id=dagster_run_id,
        mlflow_run_id=mlflow_run_id,
        model=model,
        run_config=run_config,
    )
