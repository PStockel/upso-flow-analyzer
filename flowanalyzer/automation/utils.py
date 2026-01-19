"""
Functions needed for  applying sensors for the purpose of scheduling and triggering pipelines.
"""

import datetime
import logging
import time
from pathlib import Path

from dagster import (
    DagsterRunStatus,
    RunsFilter,
    SensorEvaluationContext,
)

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.resources import EmatInputStorageConfig, OutputStorageConfig
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import load_from_json, load_from_yaml, store_in_json


# TODO (André): This does not capture all parameters of the run config,
# e.g. if a different model is used to process the file, it
# won't get processed again.
# TODO (André): Having the timestamp only might lead to issues if
# file name structure changes. Consider storing file names instead of timestamps.
def update_processed_timestamps(
    files: list[EmatSensorDataFile],
    output_storage: DataStorage,
    job_name: str,
    logger: logging.Logger,
):
    """
    Update list of processed timestamps for a specific job and save to the respective json file.
    Args:
        output_storage: Storage where the output files of the job should be saved.
        job_name: Name of the job.
        files (list[EmatSensorDataFile]): The list of processed files.
        logger (logging.Logger): Logger to use.
    """

    processed_file_path = Path(job_name, Filenames.processed_files_json)
    try:
        processed_timestamps = load_from_json(
            input_storage=output_storage, file_path=processed_file_path
        )
    except FileNotFoundError:
        logger.warning(
            f"Processed timestamp file not found: {processed_file_path}. Skipping load"
            f"and returning empty list.",
        )
        processed_timestamps = []

    for file in files:
        processed_timestamps.append(file.dt_timestamp.strftime("%Y-%m-%d %H:%M:%S"))
    store_in_json(
        output_storage=output_storage, file_path=processed_file_path, data=processed_timestamps
    )
    logger.info(f"Processed timestamps saved to '{processed_file_path}'")


def convert_datetime_entries_to_str(data: dict | list, time_format: str = "%Y-%m-%d %H:%M:%S"):
    """
    Convert datetime fields in input data to strings. Input data can be dictionaries or lists.
    All entries with '_time' suffix are converted to string in time_format if they are
    a datetime object.

    Args:
        data: Data to convert.
        time_format: Time format to convert the timestamps into.

    Returns:
        Data with all entries with '_time' suffix converted to time_format.
    """
    if isinstance(data, dict):
        new_dict = {}
        for key, value in data.items():
            if (
                isinstance(value, datetime.datetime)
                and isinstance(key, str)
                and key.endswith("_time")
            ):
                # Konvertierung in den gewünschten String
                new_dict[key] = value.strftime(time_format)
            else:
                # Rekursiv fortfahren, falls es sich um einen Container handelt
                new_dict[key] = convert_datetime_entries_to_str(value, time_format)
        return new_dict

    elif isinstance(data, list):
        return [convert_datetime_entries_to_str(item, time_format) for item in data]
    else:
        return data


def load_job_configurations(
    config_storage: DataStorage,
    job_name: str,
    logger: logging.Logger,
) -> list[dict]:
    """
    Get the pipeline configuration for the specified job from the configurations folder
    Args:
        config_storage (DataStorage): The configuration data storage.
        job_name (str): The name of the job to get the configuration for.
        logger (logging.Logger): The logger to use for logging.
    Returns:
        job_config (list[dict]): List of job configuration dictionaries
            from the loaded yaml file.
    """
    load_start_time = time.time()
    job_configurations = []

    logger.info("[TIMING] Starting job configuration loading")
    list_start = time.time()
    file_paths = config_storage.ls()
    job_config_files = [file_path for file_path in file_paths if job_name in file_path]
    list_elapsed = time.time() - list_start
    logger.info(
        f"[TIMING] Config files listing completed: {list_elapsed:.3f}s "
        f"({len(job_config_files)} config files found)"
    )

    if not job_config_files:
        logger.warning(
            f"No configuration files found in {config_storage.base_path} for job {job_name}."
            f"Skipping load and returning empty configuration.",
        )
        return job_configurations

    logger.info(f"[TIMING] Loading {len(job_config_files)} config files")
    load_files_start = time.time()
    for i, job_config_file_path in enumerate(job_config_files):
        sensor_id = job_config_file_path.split("_sen_")[-1].split("_exp_")[0]
        experiment_id = job_config_file_path.split("_exp_")[-1].split(".")[0]

        config_file_path = f"{job_name}_sen_{sensor_id}_exp_{experiment_id}.yaml"
        logger.info(f"Loading configuration from '{config_file_path}'")

        file_load_start = time.time()
        try:
            job_config = load_from_yaml(input_storage=config_storage, file_path=config_file_path)
            job_configurations.append(job_config)
            file_load_elapsed = time.time() - file_load_start
            logger.info(
                f"[TIMING] Config file {i + 1}/{len(job_config_files)} loaded: "
                f"{file_load_elapsed:.3f}s"
            )
        except Exception:
            file_load_elapsed = time.time() - file_load_start
            logger.warning(
                f"Configuration file with path {config_file_path} could not be loaded. File "
                f"skipped. Time: {file_load_elapsed:.3f}s",
            )

    load_files_elapsed = time.time() - load_files_start
    logger.info(
        f"[TIMING] All config files loading completed: {load_files_elapsed:.3f}s "
        f"({len(job_configurations)} configs loaded)"
    )

    load_elapsed = time.time() - load_start_time
    logger.info(f"[TIMING] load_job_configurations total: {load_elapsed:.3f}s")

    return job_configurations


def get_oldest_unprocessed_hour(
    input_files: list[EmatSensorDataFile],
    output_storage: DataStorage,
    job_name: str,
    logger: logging.Logger,
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """
    Get the oldest unprocessed hour (start and stop time) of input file timestamps. Comparing input
    file timestamps with the list of unprocessed file timestamps loaded "processed_files.json" in
    output_storage. Translating input file timestamps to hourly date time
    (example: 2025-10-10 12:35:15 -> 2025-10-10 12:00:00).
    If all files have been processed, start and stop times are None.

    Args:
        input_files (list[EmatSensorDataFile]): The list of all sensor data.
        output_storage (DataStorage): The output data storage.
        job_name (str): The name of the job to collect unprocessed files for.
        logger (logging.Logger): The logger to use.
    Returns:
        tuple[datetime, datetime]: The oldest unprocessed hour of input file timestamps (start
            and stop time)
    """
    start_time = time.time()

    processed_timestamps = get_processed_timestamps(
        job_name=job_name,
        output_storage=output_storage,
        logger=logger,
    )

    compute_start = time.time()
    input_timestamps = [file.dt_timestamp for file in input_files]
    unprocessed_hours = {
        input_timestamp.replace(minute=0, second=0)
        for input_timestamp in input_timestamps
        if input_timestamp not in processed_timestamps
    }
    if not unprocessed_hours:
        elapsed = time.time() - start_time
        logger.info(
            f"[TIMING] get_oldest_unprocessed_hour completed (no unprocessed): {elapsed:.3f}s"
        )
        return None, None
    oldest_unprocessed_hour_start = sorted(list(unprocessed_hours))[0]
    oldest_unprocessed_hour_stop = oldest_unprocessed_hour_start + datetime.timedelta(hours=1)

    compute_elapsed = time.time() - compute_start
    elapsed = time.time() - start_time
    logger.info(
        f"[TIMING] get_oldest_unprocessed_hour completed: {elapsed:.3f}s "
        f"(compute: {compute_elapsed:.3f}s, {len(unprocessed_hours)} unprocessed hours)"
    )

    return oldest_unprocessed_hour_start, oldest_unprocessed_hour_stop


# (André): Is this better than simply listing the files in the output storage?
def get_processed_timestamps(
    job_name: str,
    output_storage: DataStorage,
    logger: logging.Logger,
    time_format: str = "%Y-%m-%d %H:%M:%S",
    time_zone: datetime.timezone = datetime.UTC,
) -> list[datetime.datetime | None]:
    """
    Returns list of processed timestamps from given output data storage and job name.

    Args:
        job_name: The name of the job to collect processed files for.
        output_storage: The output data storage.
        logger: The logger to use for logging.
        time_format: The time format of stored timestamps. Defaults to "%Y-%m-%d %H:%M:%S".
        time_zone: The time zone of stored timestamps. Default to UTC

    Returns:
        list[datetime.datetime]: Timestamp list of previously processed files.
    """
    start_time = time.time()
    processed_file_path = Path(job_name, Filenames.processed_files_json)

    load_start = time.time()
    try:
        processed_timestamps = load_from_json(output_storage, processed_file_path)
        load_elapsed = time.time() - load_start

        parse_start = time.time()
        processed_timestamps_utc = [
            datetime.datetime.strptime(timestamp, time_format).replace(tzinfo=time_zone)
            for timestamp in processed_timestamps
        ]
        parse_elapsed = time.time() - parse_start

        elapsed = time.time() - start_time
        logger.info(
            f"[TIMING] get_processed_timestamps completed: {elapsed:.3f}s "
            f"(load: {load_elapsed:.3f}s, parse: {parse_elapsed:.3f}s, "
            f"{len(processed_timestamps_utc)} timestamps)"
        )
    except FileNotFoundError:
        load_elapsed = time.time() - load_start
        logger.warning(
            f"Processed timestamps file not found: {processed_file_path}."
            f" Skipping load and returning empty list. Time: {load_elapsed:.3f}s",
        )
        processed_timestamps_utc = []
    return processed_timestamps_utc


def get_active_job_runs(context: SensorEvaluationContext, job_name: str) -> list:
    """Check for active runs (queueing)
    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        job_name (str): The name of the job to check for active runs.
    Returns:
        active_runs: A list of active runs for the specified job.
    """
    start_time = time.time()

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
            ),
        )
    ]

    elapsed = time.time() - start_time
    context.log.info(
        f"[TIMING] get_active_job_runs completed: {elapsed:.3f}s ({len(active_runs)} active runs)"
    )

    return active_runs


def get_input_storage_from_job_config(job_config: dict) -> DataStorage:
    """
    Configure and initialize input storage from a job configuration dictionary.
    We assume that the input storage is of type EmatInputStorage.

    Args:
        job_config: The job configuration dictionary.

    Returns:
        DataStorage: The input data storage.
    """
    resource_config = EmatInputStorageConfig(
        **job_config["resources"]["emat_input_storage"]["config"]
    )

    data_path = get_joined_path(
        resource_config.input_base_path,
        [
            resource_config.sensor_id,
            resource_config.subfolder,
            resource_config.experiment_id,
        ]
        if resource_config.subfolder
        else [resource_config.sensor_id, resource_config.experiment_id],
    )
    input_storage = create_data_storage(data_path)
    return input_storage


def get_output_storage_from_job_config(job_config: dict) -> DataStorage:
    """
    Configure and initialize output storage from a job configuration dictionary.

    Args:
        job_config: The job configuration dictionary.

    Returns:
        DataStorage: The output data storage.
    """

    resource_config = OutputStorageConfig(**job_config["resources"]["output_storage"]["config"])

    data_path = get_joined_path(
        resource_config.output_base_path,
        [resource_config.sensor_id, resource_config.experiment_id],
    )
    output_storage = create_data_storage(data_path)
    return output_storage
