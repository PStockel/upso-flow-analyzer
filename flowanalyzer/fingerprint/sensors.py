"""
Dagster sensor for fingerprint jobs. Checks input_storage hourly for new files and triggers
the pipelines for new 1h windows.
Implements run queueing: only one run at a time, new windows are queued.
"""

from datetime import datetime

from dagster import (
    SensorEvaluationContext,
    SensorResult,
    sensor,
)

from flowanalyzer.automation.scheduling import (
    check_for_active_runs,
    collect_unprocessed_files,
    get_pipeline_configuration,
    trigger_pipeline_for_window,
)
from flowanalyzer.data.configs import LoadEmatSensorDataConfig
from flowanalyzer.utils.filenames import Jobnames


@sensor(
    name="inference_sensor",
    job_name=Jobnames.inference,
    minimum_interval_seconds=120,
    required_resource_keys={"input_storage", "output_storage"},
)
def inference_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for new files every hour. If new 1h windows are found, triggers
    inference job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    job_name = Jobnames.inference

    configuration_dict = get_pipeline_configuration(context, output_store, job_name)

    sensor_config = LoadEmatSensorDataConfig(
        **configuration_dict["ops"]["load_emat_sensor_files"]["config"]
    )

    new_files = collect_unprocessed_files(
        context, input_store, output_store, sensor_config, job_name
    )

    new_windows = []
    for file_timestamp in new_files:
        dt = datetime.strptime(file_timestamp, "%Y-%m-%d %H:%M:%S")
        dt = dt.replace(minute=0, second=0, microsecond=0)
        new_windows.append(dt.strftime("%Y-%m-%d %H:00:00"))
    new_windows = list(dict.fromkeys(new_windows))

    active_runs = check_for_active_runs(context, job_name)
    if active_runs:
        context.log.info(f"Active runs for {job_name}: {active_runs}")
        return SensorResult(run_requests=[], cursor=context.cursor)

    # Trigger only the oldest new window
    if new_windows:
        run_request = trigger_pipeline_for_window(
            context, job_name, new_windows[0], configuration_dict
        )
        return SensorResult(
            run_requests=[run_request],
            cursor=context.cursor,
        )
    else:
        context.log.info(
            f"No new windows to process for {job_name} between "
            f"{sensor_config.start_time} and {sensor_config.stop_time}"
        )
        return SensorResult(run_requests=[], cursor=context.cursor)


@sensor(
    name="postprocessing_train_sensor",
    job_name=Jobnames.postprocessing_train,
    minimum_interval_seconds=120,
    required_resource_keys={"input_storage", "output_storage"},
)
def postprocessing_train_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for new files every hour. If new 1h windows are found, triggers the
    fingerprint postprocessing_train job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    job_name = Jobnames.postprocessing_train

    configuration_dict = get_pipeline_configuration(context, output_store, job_name)

    sensor_config = LoadEmatSensorDataConfig(
        **configuration_dict["ops"]["load_emat_sensor_files"]["config"]
    )

    new_files = collect_unprocessed_files(
        context, input_store, output_store, sensor_config, job_name
    )

    new_windows = []
    for file_timestamp in new_files:
        dt = datetime.strptime(file_timestamp, "%Y-%m-%d %H:%M:%S")
        dt = dt.replace(minute=0, second=0, microsecond=0)
        new_windows.append(dt.strftime("%Y-%m-%d %H:00:00"))
    new_windows = list(dict.fromkeys(new_windows))

    active_runs = check_for_active_runs(context, job_name)
    if active_runs:
        context.log.info(f"Active runs for {job_name}: {active_runs}")
        return SensorResult(run_requests=[], cursor=context.cursor)

    # Trigger only the oldest new window
    if new_windows:
        run_request = trigger_pipeline_for_window(
            context, job_name, new_windows[0], configuration_dict
        )
        return SensorResult(
            run_requests=[run_request],
            cursor=context.cursor,
        )
    else:
        context.log.info(
            f"No new windows to process for {job_name} between "
            f"{sensor_config.start_time} and {sensor_config.stop_time}"
        )
        return SensorResult(run_requests=[], cursor=context.cursor)
