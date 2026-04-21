"""
Dagster sensor module for job automation.
"""

from dagster import (
    DagsterRunStatus,
    DefaultSensorStatus,
    RunStatusSensorContext,
    SensorEvaluationContext,
    SensorResult,
    run_status_sensor,
    sensor,
)
from flowanalyzer.automation.autocalibration import autocalibration_job_sensor
from flowanalyzer.automation.emlichheim import emlichheim_job_sensor
from flowanalyzer.automation.fingerprint import fingerprint_job_sensor
from flowanalyzer.automation.flowregime import flowfeature_job_sensor
from flowanalyzer.automation.reference import preprocess_process_data_job_sensor
from flowanalyzer.constants import SECONDS_IN_HOUR
from flowanalyzer.utils.filenames import Jobnames
from flowanalyzer.utils.jobhistory import store_error_message, store_job_history


@sensor(
    name="fingerprint_inference_sensor",
    job_name=Jobnames.fingerprint_inference,
    minimum_interval_seconds=180,
    required_resource_keys={"emat_input_storage", "output_storage", "configuration_storage"},
)
def fingerprint_inference_sensor(context: SensorEvaluationContext):
    """
    Sensor to trigger fingerprint inference jobs.

    Monitors for new EMAT sensor HDF5 files and triggers fingerprint inference
    jobs for the oldest unprocessed hourly time window. Evaluates every 180 seconds.

    Args:
        context (SensorEvaluationContext): The sensor evaluation context.

    Returns:
        list[RunRequest]: List of run requests to trigger.
    """
    run_requests = fingerprint_job_sensor(
        context=context,
        job_name=Jobnames.fingerprint_inference,
        config_storage=context.resources.configuration_storage,
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)


@sensor(
    name="preprocess_field_process_data_sensor",
    job_name=Jobnames.preprocess_field_process_data,
    minimum_interval_seconds=SECONDS_IN_HOUR,
    required_resource_keys={
        "reference_storage",
        "reference_output_storage",
        "configuration_storage",
    },
)
def preprocess_field_process_data_sensor(context: SensorEvaluationContext):
    """
    Sensor to trigger preprocess field process data jobs.

    Monitors for new EMAT sensor HDF5 files and triggers preprocess field process data
    jobs for the oldest unprocessed hourly time window. Evaluates every SECONDS_IN_HOUR seconds.

    Args:
        context (SensorEvaluationContext): The sensor evaluation context.

    Returns:
        list[RunRequest]: List of run requests to trigger.
    """
    run_requests = preprocess_process_data_job_sensor(
        context=context,
        job_name=Jobnames.preprocess_field_process_data,
        config_storage=context.resources.configuration_storage,
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)


@sensor(
    name="autocalibration_inference_sensor",
    job_name=Jobnames.autocalibration_inference,
    minimum_interval_seconds=180,
    required_resource_keys={"output_storage", "configuration_storage"},
)
def autocalibration_inference_sensor(context: SensorEvaluationContext):
    """
    Sensor to trigger autocalibration inference jobs.

    Monitors for new fingerprint embedding files and triggers autocalibration
    inference jobs for the oldest unprocessed hourly time window. Evaluates every
    180 seconds.

    Args:
        context (SensorEvaluationContext): The sensor evaluation context.

    Returns:
        list[RunRequest]: List of run requests to trigger.
    """
    run_requests = autocalibration_job_sensor(
        context=context,
        job_name=Jobnames.autocalibration_inference,
        config_storage=context.resources.configuration_storage,
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)


@sensor(
    name="flowfeature_inference_sensor",
    job_name=Jobnames.flowfeature_inference,
    minimum_interval_seconds=180,
    required_resource_keys={"emat_input_storage", "output_storage", "configuration_storage"},
)
def flowfeature_inference_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for files between a start time (defined in the configuration)
    and current time.
    If new files are found, the sensor triggers the flowfeature inference job for the new file.
    """

    config_storage = context.resources.configuration_storage
    job_name = Jobnames.flowfeature_inference

    run_requests = flowfeature_job_sensor(
        context=context,
        job_name=job_name,
        config_storage=config_storage,
    )

    return SensorResult(run_requests=run_requests, cursor=context.cursor)


# add sensor for emlichheim jobs
@sensor(
    name="emlichheim_inference_sensor",
    job_name=Jobnames.emlichheim_inference,
    minimum_interval_seconds=180,
    required_resource_keys={"emat_input_storage", "output_storage", "configuration_storage"},
    default_status=DefaultSensorStatus.STOPPED,
)
def emlichheim_inference_sensor(context: SensorEvaluationContext):
    """Sensor to trigger Emlichheim doppler extraction inference jobs.

    Monitors for new EMAT sensor HDF5 files and triggers Emlichheim inference
    jobs to process doppler signals using the noise cleaning model. Evaluates
    every 180 seconds.

    Args:
        context: The sensor evaluation context.

    Returns:
        SensorResult with run requests and cursor.
    """
    config_storage = context.resources.configuration_storage
    job_name = Jobnames.emlichheim_inference

    run_requests = emlichheim_job_sensor(
        context=context,
        job_name=job_name,
        config_storage=config_storage,
    )
    return SensorResult(run_requests=run_requests, cursor=context.cursor)


@run_status_sensor(
    DagsterRunStatus.SUCCESS,
    monitor_all_code_locations=True,  # or any other status you want to monitor
    default_status=DefaultSensorStatus.RUNNING,
)
def run_success_sensor(context: RunStatusSensorContext):
    """
    Monitors the job history for all successful Dagster runs.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
    """

    if context.dagster_run.run_config:
        store_job_history(context)
    else:
        context.log.warning(
            f"Run config for {context.dagster_run.job_name} is not defined, "
            f"skipping job history storage."
        )


@run_status_sensor(
    DagsterRunStatus.FAILURE,
    monitor_all_code_locations=True,  # or any other status you want to monitor
    default_status=DefaultSensorStatus.RUNNING,
)
def run_failure_sensor(context: RunStatusSensorContext):
    """
    Monitors the job history for all failed Dagster runs.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
    """

    if context.dagster_run.run_config:
        store_job_history(context)
        store_error_message(context)
    else:
        context.log.warning(
            f"Run config for {context.dagster_run.job_name} is not defined, "
            f"skipping job history storage."
        )


@run_status_sensor(
    DagsterRunStatus.CANCELED,
    monitor_all_code_locations=True,  # or any other status you want to monitor
    default_status=DefaultSensorStatus.RUNNING,
)
def run_canceled_sensor(context: RunStatusSensorContext):
    """
    Monitors the job history for all canceled Dagster runs.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
    """
    if context.dagster_run.run_config:
        store_job_history(context)
    else:
        context.log.warning(
            f"Run config for {context.dagster_run.job_name} is not defined, "
            f"skipping job history storage."
        )
