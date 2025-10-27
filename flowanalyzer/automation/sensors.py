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

from flowanalyzer.automation.fingerprint import fingerprint_job_sensor
from flowanalyzer.utils.filenames import Jobnames
from flowanalyzer.utils.jobhistory import store_error_message, store_job_history


@sensor(
    name="fingerprint_sensor",
    job_name=Jobnames.fingerprint_inference,
    minimum_interval_seconds=60,
    required_resource_keys={"input_storage", "output_storage", "configuration_storage"},
)
def fingerprint_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for files between a start and stop time defined in the configuration
    file of the correpsoding job (OUTPUT_STORAGE/sensor_configuration/03_job_inference.yaml).
    If new 1h windows are found, triggers inference job for each window.
    Only one run is triggered at a time (queueing).
    """
    config_store = context.resources.configuration_storage
    job_name = Jobnames.fingerprint_inference

    run_requests = fingerprint_job_sensor(
        context,
        job_name=job_name,
        config_store=config_store,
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
