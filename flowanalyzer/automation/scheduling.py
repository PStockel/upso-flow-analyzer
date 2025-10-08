"""
Functions needed for  applying sensors for the purpose of scheduling and triggering pipelines.
"""

from datetime import datetime, timedelta
from pathlib import Path

from dagster import (
    AssetExecutionContext,
    DagsterRunStatus,
    RunRequest,
    RunsFilter,
    SensorEvaluationContext,
)

from flowanalyzer.data.configs import LoadEmatSensorDataConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import load_from_json, load_from_yaml, store_in_json


def update_processed_files(context: AssetExecutionContext, files: list[EmatSensorDataFile]):
    """
    Update list of processed files for a specific job and save to the respective json file.
    Args:
        context (AssetExecutionContext): The asset execution context.
        files (list[EmatSensorDataFile]): The list of processed files.
    """
    output_store = context.resources.output_storage

    processed_file_path = Path(context.job_name, Filenames.processed_files_json)
    try:
        processed_files = load_from_json(input_storage=output_store, file_path=processed_file_path)
    except FileNotFoundError:
        context.log.warning(
            f"Processed files file not found: {processed_file_path}. Skipping load"
            f"and returning empty file list."
        )
        processed_files = []

    for file in files:
        processed_files.append(file.dt_timestamp.strftime("%Y-%m-%d %H:%M:%S"))
    store_in_json(output_storage=output_store, file_path=processed_file_path, data=processed_files)


def trigger_pipeline_for_window(
    context: SensorEvaluationContext, job_name: str, window: str, configuration_dict: dict
) -> RunRequest:
    """
    Trigger the specified pipeline for the given time window.

    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        job_name (str): The name of the job to trigger.
        window (str): The time window to trigger the job for.
        configuration_dict (dict): The pipeline configuration dictionary.
    Returns:
        RunRequest: The run request for the triggered pipeline.
    """

    global_start_time = configuration_dict["ops"]["load_emat_sensor_files"]["config"]["start_time"]
    global_stop_time = configuration_dict["ops"]["load_emat_sensor_files"]["config"]["stop_time"]

    start_time = window
    stop_time = (datetime.strptime(window, "%Y-%m-%d %H:00:00") + timedelta(hours=1)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    run_config = configuration_dict
    run_config["ops"]["load_emat_sensor_files"]["config"]["start_time"] = start_time
    run_config["ops"]["load_emat_sensor_files"]["config"]["stop_time"] = stop_time

    context.log.info(
        f"Triggering {job_name} for window {window} between "
        f"{global_start_time} and {global_stop_time}"
    )

    return RunRequest(run_config=run_config)


def get_pipeline_configuration(
    context: SensorEvaluationContext, output_store: DataStorage, job_name: str
) -> dict:
    """
    Get the pipeline configuration for the specified job from the configurations folder
    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        output_store (DataStorage): The output data storage.
        job_name (str): The name of the job to get the configuration for.
    Returns:
        configuration_dict (dict): The pipeline configuration dictionary from the loaded yaml file.
    """
    config_file_path = f"{job_name}.yaml"
    try:
        configuration_dict = load_from_yaml(output_store, config_file_path)
        return configuration_dict
    except FileNotFoundError:
        context.log.warning(
            f"Configuration file not found: {config_file_path}. Skipping load and"
            f" returning empty configuration."
        )
        return {}


def collect_unprocessed_files(
    context: SensorEvaluationContext,
    input_store: DataStorage,
    output_store: DataStorage,
    sensor_config: LoadEmatSensorDataConfig,
    job_name: str,
) -> list[str]:
    """
    Collect unprocessed files for the specified job.
    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        input_store (DataStorage): The input data storage.
        output_store (DataStorage): The output data storage.
        sensor_config (LoadEmatSensorDataConfig): The sensor configuration.
        job_name (str): The name of the job to collect unprocessed files for.
    Returns:
        list[str]: A list of timestamps (str) of the unprocessed files.
    """

    # Load processed files
    processed_file_path = Path(job_name, Filenames.processed_files_json)
    try:
        processed_files = load_from_json(output_store, processed_file_path)
    except FileNotFoundError:
        context.log.warning(
            f"Processed windows file not found: {processed_file_path}."
            f" Skipping load and returning empty file list."
        )
        processed_files = []

    all_files = collect_sensor_files(
        data_storage=input_store,
        start_time=sensor_config.start_time,  # earliest possible
        stop_time=sensor_config.stop_time,  # latest possible
        filter_str=sensor_config.filter_string,
        file_extension=sensor_config.file_extension,
        logger=context.log,
    )

    # Map files to hourly files
    available_files = []
    for file in all_files:
        available_files.append(file.dt_timestamp.strftime("%Y-%m-%d %H:%M:%S"))

    # Find new files
    new_files = [
        datetime.strptime(w, "%Y-%m-%d %H:%M:%S")
        for w in available_files
        if w not in processed_files
    ]
    new_files.sort()  # oldest first
    new_files = [dt.strftime("%Y-%m-%d %H:%M:%S") for dt in new_files]

    return new_files


def check_for_active_runs(context: SensorEvaluationContext, job_name: str) -> list:
    """Check for active runs (queueing)
    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        job_name (str): The name of the job to check for active runs.
    Returns:
        active_runs: A list of active runs for the specified job.
    """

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
    return active_runs
