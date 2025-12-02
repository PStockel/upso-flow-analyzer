"""This sensor monitors the job history for all Dagster runs."""

from dagster import (
    DagsterRunStatus,
    DefaultSensorStatus,
    RunStatusSensorContext,
    run_status_sensor,
)

from flowanalyzer.utils.jobhistory import store_error_message, store_job_history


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
