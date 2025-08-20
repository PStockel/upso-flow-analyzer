"""
Dagster sensor for fingerprint jobs. Checks input_storage hourly for new files and triggers
the pipelines for new 1h windows.
Implements run queueing: only one run at a time, new windows are queued.
"""

from datetime import datetime, timedelta

from dagster import (
    DagsterRunStatus,
    RunRequest,
    RunsFilter,
    SensorEvaluationContext,
    SensorResult,
    sensor,
)

from flowanalyzer.data.configs import LoadEmatSensorDataConfig
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.utils.filenames import Filenames, Jobnames
from flowanalyzer.utils.storeutils import load_from_json, load_from_yaml, store_in_json


@sensor(
    name="inference_sensor",
    job_name=Jobnames.inference,
    minimum_interval_seconds=120,
    required_resource_keys={"input_storage", "output_storage", "sensor_configuration_storage"},
)
def inference_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for new files every hour. If new 1h windows are found, triggers
    inference job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    configuration_store = context.resources.sensor_configuration_storage
    job_name = Jobnames.inference

    # List all files in input_storage
    config_file_path = f"{job_name}.yaml"
    if configuration_store.exists(config_file_path):
        configuration_dict = load_from_yaml(configuration_store, config_file_path)
    else:
        context.log.warning(f"Configuration file not found: {config_file_path}")

    sensor_config = LoadEmatSensorDataConfig(
        **configuration_dict["ops"]["load_emat_sensor_files"]["config"]
    )

    # Load processed windows
    processed_file_path = f"{job_name}/{Filenames.processed_files_json}"
    if output_store.exists(processed_file_path):
        processed_windows = load_from_json(output_store, processed_file_path)
    else:
        context.log.warning(f"Processed windows file not found: {processed_file_path}")
        processed_windows = []

    # Only use start times for comparison
    processed_start_times = set(w["start_time"] for w in processed_windows)

    all_files = collect_sensor_files(
        data_storage=input_store,
        start_time=sensor_config.start_time,  # earliest possible
        stop_time=sensor_config.stop_time,  # latest possible
        filter_str=sensor_config.filter_string,
        file_extension=sensor_config.file_extension,
        logger=context.log,
    )

    # Map files to hourly windows
    window_files = {}
    for file in all_files:
        dt = file.dt_timestamp.replace(minute=0, second=0, microsecond=0)
        window_key = dt.strftime("%Y-%m-%d %H:00:00")
        window_files.setdefault(window_key, []).append(file.filepath)

    # Find new windows
    new_windows = [w for w in window_files if w not in processed_start_times]
    new_windows.sort()  # oldest first

    # Check for active runs (queueing)
    active_runs = [
        r
        for r in context.instance.get_runs(
            filters=RunsFilter(
                job_name=job_name,
                statuses=[
                    DagsterRunStatus.STARTED,
                    DagsterRunStatus.STARTING,
                    DagsterRunStatus.QUEUED,
                    DagsterRunStatus.CANCELING,
                ],
            )
        )
    ]

    if active_runs:
        context.log.info(f"Active runs for {job_name}: {active_runs}")
        return SensorResult(run_requests=[], cursor=context.cursor)

    # Trigger only the oldest new window
    if new_windows:
        window = new_windows[0]
        start_time = window
        stop_time = (datetime.strptime(window, "%Y-%m-%d %H:00:00") + timedelta(hours=1)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        run_config = configuration_dict
        run_config["ops"]["load_emat_sensor_files"]["config"]["start_time"] = start_time
        run_config["ops"]["load_emat_sensor_files"]["config"]["stop_time"] = stop_time
        context.log.info(
            f"Triggering {job_name} for window {window} between "
            f"{sensor_config.start_time} and {sensor_config.stop_time}"
        )

        window_dict = {
            "start_time": start_time,
            "stop_time": stop_time,
        }
        processed_windows.append(window_dict)
        store_in_json(output_store, processed_file_path, processed_windows)
        return SensorResult(
            run_requests=[RunRequest(run_key=window, run_config=run_config)],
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
    required_resource_keys={"input_storage", "output_storage", "sensor_configuration_storage"},
)
def postprocessing_train_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for new files every hour. If new 1h windows are found, triggers the
    fingerprint postprocessing_train job for each window.
    Only one run is triggered at a time (queueing).
    """
    input_store = context.resources.input_storage
    output_store = context.resources.output_storage
    configuration_store = context.resources.sensor_configuration_storage
    job_name = Jobnames.postprocessing_train

    # List all files in input_storage
    config_file_path = f"{job_name}.yaml"
    if configuration_store.exists(config_file_path):
        configuration_dict = load_from_yaml(configuration_store, config_file_path)
    else:
        context.log.warning(f"Configuration file not found: {config_file_path}")

    sensor_config = LoadEmatSensorDataConfig(
        **configuration_dict["ops"]["load_emat_sensor_files"]["config"]
    )

    # Load processed windows
    processed_file_path = f"{job_name}/{Filenames.processed_files_json}"
    if output_store.exists(processed_file_path):
        processed_windows = load_from_json(output_store, processed_file_path)
    else:
        context.log.warning(f"Processed windows file not found: {processed_file_path}")
        processed_windows = []

    # Only use start times for comparison
    processed_start_times = set(w["start_time"] for w in processed_windows)

    all_files = collect_sensor_files(
        data_storage=input_store,
        start_time=sensor_config.start_time,  # earliest possible
        stop_time=sensor_config.stop_time,  # latest possible
        filter_str=sensor_config.filter_string,
        file_extension=sensor_config.file_extension,
        logger=context.log,
    )

    # Map files to hourly windows
    window_files = {}
    for file in all_files:
        dt = file.dt_timestamp.replace(minute=0, second=0, microsecond=0)
        window_key = dt.strftime("%Y-%m-%d %H:00:00")
        window_files.setdefault(window_key, []).append(file.filepath)

    # Find new windows
    new_windows = [w for w in window_files if w not in processed_start_times]
    new_windows.sort()  # oldest first

    # Check for active runs (queueing)
    active_runs = [
        r
        for r in context.instance.get_runs(
            filters=RunsFilter(
                job_name=job_name,
                statuses=[
                    DagsterRunStatus.STARTED,
                    DagsterRunStatus.STARTING,
                    DagsterRunStatus.QUEUED,
                    DagsterRunStatus.CANCELING,
                ],
            )
        )
    ]

    if active_runs:
        context.log.info(f"Active runs for {job_name}: {active_runs}")
        return SensorResult(run_requests=[], cursor=context.cursor)

    # Trigger only the oldest new window
    if new_windows:
        window = new_windows[0]
        start_time = window
        stop_time = (datetime.strptime(window, "%Y-%m-%d %H:00:00") + timedelta(hours=1)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        run_config = configuration_dict
        run_config["ops"]["load_emat_sensor_files"]["config"]["start_time"] = start_time
        run_config["ops"]["load_emat_sensor_files"]["config"]["stop_time"] = stop_time
        context.log.info(
            f"Triggering {job_name} for window {window} between "
            f"{sensor_config.start_time} and {sensor_config.stop_time}"
        )

        window_dict = {
            "start_time": start_time,
            "stop_time": stop_time,
        }
        processed_windows.append(window_dict)
        store_in_json(output_store, processed_file_path, processed_windows)
        return SensorResult(
            run_requests=[RunRequest(run_key=window, run_config=run_config)],
            cursor=context.cursor,
        )
    else:
        context.log.info(
            f"No new windows to process for {job_name} between "
            f"{sensor_config.start_time} and {sensor_config.stop_time}"
        )
        return SensorResult(run_requests=[], cursor=context.cursor)
