"""
Functions needed for  applying sensors for the purpose of scheduling and triggering pipelines.
"""

import copy
import datetime
import logging
from pathlib import Path

import polars as pl

from dagster import (
    DagsterRun,
    DagsterRunStatus,
    RunRequest,
    RunsFilter,
    SensorEvaluationContext,
)
from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.reference.core.aligntime import detect_datetime_formats_from_series
from flowanalyzer.resources import (
    EmatInputStorageConfig,
    OutputStorageConfig,
    ReferenceOutputStorageConfig,
    ReferenceStorageConfig,
)
from flowanalyzer.utils.filenames import Jobnames
from flowanalyzer.utils.storeutils import load_from_yaml


def extract_timestamp_from_filename(
    filename: str,
    format: str = "%Y%m%d_%H%M%S",
    logger: logging.Logger | None = None,
) -> datetime.datetime | None:
    """
    Extract timestamp from EMAT sensor filename.

    Expected format: *_YYYYMMDD_hhmmss_xxx.hdf5
    where xxx is a 3-digit number

    Args:
        filename: The filename to parse
        format: The datetime format to parse the timestamp. Defaults to "%Y%m%d_%H%M%S".
        logger: Optional logger for warnings

    Returns:
        datetime.datetime with UTC timezone or None if parsing fails
    """

    format_parts = len(format.split("_"))
    try:
        # Extract datetime string, excluding the 3-digit suffix before file extension
        # e.g., "sensor_data_20250115_143000_001.hdf5" -> "20250115_143000"
        datetime_str = "_".join(
            filename.split(".", maxsplit=1)[0].split("_")[-format_parts - 1 : -1]
        )
        dt_timestamp = datetime.datetime.strptime(datetime_str, format).replace(tzinfo=datetime.UTC)
        return dt_timestamp
    except (ValueError, IndexError) as e:
        if logger:
            logger.warning(
                f"Failed to extract timestamp from filename | filename={filename} error={e} | "
                f"Cound not extract timestmap from {datetime_str} with format: *{format}"
            )
        return None


def get_input_file_timestamps(
    storage: DataStorage,
    start_time: datetime.datetime,
    stop_time: datetime.datetime,
    filter_str: str,
    file_extension: str,
    logger: logging.Logger,
    time_format: str = "%Y%m%d_%H%M%S",
    sub_dir: str | Path = "",
) -> list[datetime.datetime]:
    """
    Get timestamps of sensor files from storage by parsing filenames.

    Args:
        storage: Data storage to search
        start_time: Earliest timestamp to include
        stop_time: Latest timestamp to include
        filter_str: String filter for filenames
        file_extension: File extension to filter (e.g., '.hdf5')
        logger: Logger instance
        sub_dir: Optional sub-directory within storage to search

    Returns:
        Sorted list of datetime objects representing file timestamps

    Raises:
        FileNotFoundError: If no valid files are found in the storage
    """
    logger.info(f"Listing files in storage | path={storage.base_path}/{sub_dir}")
    file_list = storage.ls(path=sub_dir, recursive=True)
    file_list = [file for file in file_list if file.endswith(file_extension)]
    if filter_str:
        file_list = [file for file in file_list if filter_str in file]

    if not file_list:
        error = FileNotFoundError(
            f"No sensor files found in {storage.base_path} with "
            f"extension {file_extension} and filter '{filter_str}'."
        )
        logger.error(error)
        raise error

    timestamps = []
    failed_parse_count = 0
    for file in file_list:
        filename = Path(file).name
        file_time_string = filename.split(".")[0].split("_", maxsplit=1)[-1]
        if not time_format:
            logger.info(f"Extracted time stamp : {file_time_string}")
            time_format = detect_datetime_formats_from_series(
                series=pl.Series("filename", [file_time_string])
            )
            logger.info(
                f"Detected time format '{time_format}' for input files in storage "
                f"{storage.base_path}. "
                f"Using this format to extract timestamps from filenames."
            )
        timestamp = extract_timestamp_from_filename(
            file_time_string, format=time_format, logger=logger
        )
        if timestamp is not None:
            # Filter by time range
            if start_time.timestamp() <= timestamp.timestamp() < stop_time.timestamp():
                timestamps.append(timestamp)
        else:
            failed_parse_count += 1

    if not timestamps:
        if failed_parse_count == len(file_list):
            error = FileNotFoundError(
                f"No valid sensor files found in {storage.base_path} | "
                f"All {len(file_list)} files failed timestamp parsing. "
                f"Expected with time format: {time_format}"
            )
        elif failed_parse_count > 0:
            error = FileNotFoundError(
                f"No sensor files found in {storage.base_path} between {start_time} and "
                f"{stop_time} | extension={file_extension} filter='{filter_str}' | "
                f"{failed_parse_count}/{len(file_list)} files failed timestamp parsing"
            )
        else:
            error = FileNotFoundError(
                f"No sensor files found in {storage.base_path} between {start_time} and "
                f"{stop_time} | extension={file_extension} filter='{filter_str}' | "
                f"Found {len(file_list)} files but none in time range"
            )
        logger.error(error)
        raise error

    timestamps.sort()

    return timestamps


def update_processed_timestamps(
    files: list[DataFile],
    run_id: str,
    output_storage: DataStorage,
    job_name: str,
    logger: logging.Logger,
):
    """
    Update table of processed files with new entries. The table is stored as a parquet file in
    the output storage under the job_name directory. If the parquet file does not exist, it is
    created. If the parquet file exists, it is loaded and updated with new entries. Each entry
    corresponds to a processed file and contains the file timestamp, filename, run_id, processing
    time and an optional data tag.

    Args:
        files: The list of processed files.
        run_id: The run ID of the model/job execution.
        output_storage: Storage where the output files of the job should be saved.
        job_name: Name of the job.
        logger: Logger to use.
        data_tag: Optional string that labels the data. Defaults to 'default'.
    """
    processed_file_path = Path(job_name, "processed_files.parquet")

    # Load existing processed files or create empty DataFrame
    try:
        with output_storage.get(path=processed_file_path) as file:
            processed_df = pl.read_parquet(file)
        logger.info(
            f"Loaded existing processed files | row_count={len(processed_df)} "
            f"file_path={processed_file_path}"
        )
    except FileNotFoundError:
        logger.warning(f"Processed files table not found | file_path={processed_file_path}")
        processed_df = pl.DataFrame(
            schema={
                "file_timestamp": pl.Datetime(time_zone="UTC"),
                "filename": pl.Utf8,
                "model_run_id": pl.Utf8,
                "processed_at": pl.Datetime(time_zone="UTC"),
            }
        )

    # Get current time for all new entries
    current_time = datetime.datetime.now(tz=datetime.UTC)

    # Build list of new rows
    new_rows = []
    for file in files:
        if file.dt_timestamp is not None and isinstance(file.dt_timestamp, datetime.datetime):
            new_rows.append(
                {
                    "file_timestamp": file.dt_timestamp,
                    "filename": file.filename,
                    "model_run_id": run_id,
                    "processed_at": current_time,
                }
            )

    if not new_rows:
        logger.info("No valid files to add to processed files table")
        return

    # Create DataFrame from new rows and concatenate
    new_df = pl.DataFrame(new_rows)
    combined_df = pl.concat([processed_df, new_df])

    # Remove duplicates based on timestamp, filename, and data_tag
    # Keep the most recent processing record
    deduplicated_df = combined_df.unique(
        subset=["filename"],
        keep="last",
        maintain_order=False,
    )

    # Write parquet file
    with output_storage.open_write_stream(processed_file_path) as file:
        deduplicated_df.write_parquet(file)

    logger.info(
        f"Processed files table updated | new_entries={len(new_rows)} "
        f"total_entries={len(deduplicated_df)} file_path={processed_file_path}"
    )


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
    job_configurations = []

    file_paths = config_storage.ls()
    job_config_files = [file_path for file_path in file_paths if job_name in file_path]

    if not job_config_files:
        logger.warning(
            f"No configuration files found | job={job_name} storage_path={config_storage.base_path}"
        )
        return job_configurations

    for config_cnt, job_config_file_path in enumerate(job_config_files):
        if job_name is Jobnames.preprocess_field_process_data:
            field_id = job_config_file_path.split("_field_")[-1].split("_exp_")[0]
            subfolder = job_config_file_path.split("_exp_")[-1].split(".")[0]
            config_file_path = f"{job_name}_field_{field_id}_exp_{subfolder}.yaml"
        else:
            sensor_id = job_config_file_path.split("_sen_")[-1].split("_exp_")[0]
            experiment_id = job_config_file_path.split("_exp_")[-1].split(".")[0]
            config_file_path = f"{job_name}_sen_{sensor_id}_exp_{experiment_id}.yaml"
        logger.info(
            f"Loading configuration {config_cnt + 1}/{len(job_config_files)} | "
            f"file_path={config_file_path}"
        )

        try:
            job_config = load_from_yaml(input_storage=config_storage, file_path=config_file_path)
            job_configurations.append(job_config)
        except Exception as error:
            logger.error(f"Configuration load failed | file_path={config_file_path} error={error}")
            raise error

    logger.info(
        f"Configuration loading completed | job={job_name} loaded={len(job_configurations)} "
        f"total={len(job_config_files)}"
    )

    return job_configurations


def get_oldest_unprocessed_period(
    input_timestamps: list[datetime.datetime],
    output_storage: DataStorage,
    job_name: str,
    logger: logging.Logger,
    run_id: str = "",
    timedelta_seconds: float = 3600,
) -> tuple[datetime.datetime | None, datetime.datetime | None]:
    """
    Get the oldest unprocessed hour (start and stop time) of input file timestamps. Comparing input
    file timestamps with the list of processed file timestamps from the parquet table in
    output_storage. Translating input file timestamps to hourly date time
    (example: 2025-10-10 12:35:15 -> 2025-10-10 12:00:00).
    If all files have been processed, start and stop times are None.

    Args:
        input_timestamps: The list of all sensor data timestamps.
        output_storage: The output data storage.
        job_name: The name of the job to collect unprocessed files for.
        logger: The logger to use.
        run_id: Optional run_id to check against. If provided, only considers files
            unprocessed if they haven't been processed with this specific run_id.
            If empty string, checks all processed files regardless of run_id.
        timedelta_seconds: Timedelta in seconds to process. Defaults to 1 hour.

    Returns:
        tuple[datetime, datetime]: The oldest unprocessed hour of input file timestamps (start
            and stop time)
    """
    # Get processed timestamps, filtered by run_id if provided
    processed_files = get_processed_timestamps(
        job_name=job_name,
        output_storage=output_storage,
        logger=logger,
        run_id=run_id if run_id else None,
    )

    unprocessed_hours = {
        input_timestamp.replace(minute=0, second=0)
        for input_timestamp in input_timestamps
        if input_timestamp not in processed_files
    }

    if not unprocessed_hours:
        logger.info("No unprocessed hours identified | unprocessed_hour_count=0")
        return None, None

    oldest_unprocessed_hour_start = sorted(list(unprocessed_hours))[0]
    oldest_unprocessed_hour_stop = oldest_unprocessed_hour_start + datetime.timedelta(
        seconds=timedelta_seconds
    )
    logger.info(
        f"Oldest unprocessed hour identified | hour_start={oldest_unprocessed_hour_start} "
        f"hour_stop={oldest_unprocessed_hour_stop}"
    )

    return oldest_unprocessed_hour_start, oldest_unprocessed_hour_stop


# (André): Is this better than simply listing the files in the output storage?
def get_processed_timestamps(
    job_name: str,
    output_storage: DataStorage,
    logger: logging.Logger,
    run_id: str | None = None,
) -> list[datetime.datetime | None]:
    """
    Returns list of processed timestamps from given output data storage and job name.

    Args:
        job_name: The name of the job to collect processed files for.
        output_storage: The output data storage.
        logger: The logger to use for logging.
        run_id: Optional run_id to filter by. If provided, only returns timestamps
            for files processed with this specific run_id.

    Returns:
        list[datetime.datetime]: Timestamp list of previously processed files.
    """
    # Try parquet format first
    parquet_file_path = Path(job_name, "processed_files.parquet")
    try:
        with output_storage.get(path=parquet_file_path) as file:
            processed_df = pl.read_parquet(file)

        # Filter by run_id if provided
        if run_id:
            filtered_df = processed_df.filter(pl.col("model_run_id") == run_id)
        else:
            filtered_df = processed_df

        processed_timestamps_utc = filtered_df["file_timestamp"].to_list()

        logger.info(
            f"Processed timestamps loaded from parquet | "
            f"timestamp_count={len(processed_timestamps_utc)} "
            f"file_path={parquet_file_path} run_id={run_id or 'all'}"
        )
        return processed_timestamps_utc

    except FileNotFoundError:
        logger.info(f"Parquet file not found | file_path={parquet_file_path}")
        return []


def get_active_job_runs(context: SensorEvaluationContext, job_name: str) -> list[DagsterRun]:
    """
    Check for active runs (queueing)

    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        job_name (str): The name of the job to check for active runs.
    Returns:
        active_runs: A list of active runs for the specified job.
    """
    active_runs = [
        run
        for run in context.instance.get_runs(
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
    return active_runs


def get_storage_from_job_config(
    job_config: dict, storage_name: str = "emat_input_storage"
) -> DataStorage:
    """
    Configure and initialize storage from a job configuration dictionary. The
    'storage_name' parameter determines the type of storage, which can either be
    'emat_input_storage' or 'output_storage'. Defaults to the former.

    Args:
        job_config: The job configuration dictionary.
        storage_name: Name of the storage. Can either be 'emat_input_storage'
            or 'output_storage'. Defaults to the former.

    Returns:
        DataStorage: The data storage.
    """
    account_name = ""
    if storage_name in ["emat_input_storage", "datahandler_input_storage"]:
        resource_config = EmatInputStorageConfig(**job_config["resources"][storage_name]["config"])
        base_path = resource_config.input_base_path
        storage_path = (
            [
                resource_config.sensor_id,
                resource_config.subfolder,
                resource_config.experiment_id,
            ]
            if resource_config.subfolder
            else [resource_config.sensor_id, resource_config.experiment_id]
        )

    elif storage_name == "output_storage":
        resource_config = OutputStorageConfig(**job_config["resources"][storage_name]["config"])
        base_path = resource_config.output_base_path
        storage_path = [resource_config.sensor_id, resource_config.experiment_id]

    elif storage_name == "reference_output_storage":
        resource_config = ReferenceOutputStorageConfig(
            **job_config["resources"][storage_name]["config"]
        )
        base_path = resource_config.reference_out_base_path
        storage_path = [resource_config.field_id]
    elif storage_name == "reference_storage":
        resource_config = ReferenceStorageConfig(**job_config["resources"][storage_name]["config"])
        base_path = resource_config.reference_base_path
        storage_path = [resource_config.field_id, resource_config.subfolder]
        account_name = resource_config.account_name
    else:
        raise ValueError(
            f"Parameter 'storage_name' must either be 'emat_input_storage', "
            f"'datahandler_input_storage' or 'output_storage'. Got {storage_name=}."
        )

    data_path = get_joined_path(base_path, storage_path)
    storage = create_data_storage(data_path, account_name=account_name)
    return storage


def get_run_for_date_range(
    job_config: dict,
    start_time: str,
    stop_time: str,
    job_name: str,
    partition_key: str | None = None,
) -> RunRequest:
    """
    Create a run request for a given date range.
    The given job configuration is copied and modified to set the start and stop time and then
    used to create the run request. The original job_config is not modified.
    Job configuration is expected to have either "collect_sensor_files_op" or
    "collect_embedding_files_op" op for setting the time window and either "output_storage" or
    "emat_input_storage" resource for extracting sensor and experiment IDs.

    Args:
        job_config (dict): The configuration of the job to be triggered.
        start_time (str): The start time of data to be processed.
        stop_time (str): The stop time of data to be processed.
        job_name (str): The name of the job to trigger.
        partition_key (str): Optional partition key

    Returns:
        RunRequest: The run request for the triggered pipeline.
    """
    # Create a deep copy to avoid mutating the original config
    job_config = copy.deepcopy(job_config)

    if "collect_sensor_files_op" in job_config["ops"]:
        job_config["ops"]["collect_sensor_files_op"]["config"]["start_time"] = start_time
        job_config["ops"]["collect_sensor_files_op"]["config"]["stop_time"] = stop_time
    elif "collect_embedding_files_op" in job_config["ops"]:
        job_config["ops"]["collect_embedding_files_op"]["config"]["start_time"] = start_time
        job_config["ops"]["collect_embedding_files_op"]["config"]["stop_time"] = stop_time
    elif "collect_datahandler_files_op" in job_config["ops"]:
        job_config["ops"]["collect_datahandler_files_op"]["config"]["start_time"] = start_time
        job_config["ops"]["collect_datahandler_files_op"]["config"]["stop_time"] = stop_time
    else:
        available_ops = list(job_config.get("ops", {}).keys())
        raise ValueError(
            f"Unknown job configuration format. Cannot set time window. "
            f"Expected 'collect_sensor_files_op', 'collect_embedding_files_op' or "
            f"'collect_datahandler_files_op' in ops, "
            f"found: {available_ops}"
        )
    if "output_storage" in job_config["resources"]:
        sensor_id = job_config["resources"]["output_storage"]["config"]["sensor_id"]
        experiment_id = job_config["resources"]["output_storage"]["config"]["experiment_id"]
    elif "emat_input_storage" in job_config["resources"]:
        sensor_id = job_config["resources"]["emat_input_storage"]["config"]["sensor_id"]
        experiment_id = job_config["resources"]["emat_input_storage"]["config"]["experiment_id"]
    else:
        available_resources = list(job_config.get("resources", {}).keys())
        raise ValueError(
            f"Unknown job configuration format. Cannot extract sensor and experiment IDs. "
            f"Expected 'output_storage' or 'emat_input_storage' in resources, "
            f"found: {available_resources}"
        )
    # sanitize start_time for run_key as run keys should typically use URL-safe characters
    sanitized_start_time = start_time.replace(" ", "_").replace(":", "-")
    run_key_suffix = f"_{partition_key}" if partition_key else ""
    run_key = f"{job_name}_{sensor_id}_{experiment_id}_{sanitized_start_time}{run_key_suffix}"
    return RunRequest(
        run_key=run_key,
        run_config=job_config,
        tags={
            "sensor_id": sensor_id,
            "experiment_id": experiment_id,
            "hour_start": start_time,
            "hour_stop": stop_time,
        },
        partition_key=partition_key,
    )


def get_processdata_run_for_date_range(
    job_config: dict,
    start_time: str,
    stop_time: str,
    job_name: str,
    partition_key: str | None = None,
) -> RunRequest:
    """
    Create a run request for field process data job for a given date range.
    The given job configuration is copied and modified to set the start and stop time and then
    used to create the run request. The original job_config is not modified.

    Args:
        job_config (dict): The configuration of the job to be triggered.
        start_time (str): The start time of data to be processed.
        stop_time (str): The stop time of data to be processed.
        job_name (str): The name of the job to trigger.
        partition_key (str): Optional partition key

    Returns:
        RunRequest: The run request for the triggered pipeline.
    """
    # Create a deep copy to avoid mutating the original config
    job_config = copy.deepcopy(job_config)

    if "load_raw_process_data_op" in job_config["ops"]:
        job_config["ops"]["load_raw_process_data_op"]["config"]["start_time"] = start_time
        job_config["ops"]["load_raw_process_data_op"]["config"]["stop_time"] = stop_time
    if "align_time_process_data_op" in job_config["ops"]:
        job_config["ops"]["align_time_process_data_op"]["config"]["start_time"] = start_time
        job_config["ops"]["align_time_process_data_op"]["config"]["stop_time"] = stop_time
    if not any(
        op in job_config["ops"] for op in ["load_raw_process_data_op", "align_time_process_data_op"]
    ):
        available_ops = list(job_config.get("ops", {}).keys())
        raise ValueError(
            f"Unknown job configuration format. Cannot set time window. "
            f"Expected 'load_raw_process_data_op' in ops, "
            f"found: {available_ops}"
        )
    if "reference_storage" in job_config["resources"]:
        field_id = job_config["resources"]["reference_storage"]["config"]["field_id"]
        subfolder = job_config["resources"]["reference_storage"]["config"]["subfolder"]
    else:
        available_resources = list(job_config.get("resources", {}).keys())
        raise ValueError(
            f"Unknown job configuration format. Cannot extract sensor and experiment IDs. "
            f"Expected 'reference_storage' in resources, "
            f"found: {available_resources}"
        )
    # sanitize start_time for run_key as run keys should typically use URL-safe characters
    sanitized_start_time = start_time.replace(" ", "_").replace(":", "-")
    run_key_suffix = f"_{partition_key}" if partition_key else ""
    run_key = f"{job_name}_{field_id}_{sanitized_start_time}{run_key_suffix}"
    return RunRequest(
        run_key=run_key,
        run_config=job_config,
        tags={
            "field_id": field_id,
            "subfolder": subfolder,
            "hour_start": start_time,
            "hour_stop": stop_time,
        },
        partition_key=partition_key,
    )
