"""Utility functions for managing job history."""

import getpass
from datetime import datetime
from io import BytesIO, TextIOWrapper
from pathlib import Path

import yaml
from dagster import (
    DagsterEventType,
    DagsterRun,
    EventLogRecord,
    EventRecordsFilter,
    RunRecord,
    RunsFilter,
    RunStatusSensorContext,
)

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.utils.coderversion import get_code_version
from flowanalyzer.utils.filenames import Dirnames


def get_history_path(run: DagsterRun, start_time: str) -> Path:
    """
    Constructs the file path for the job history based on the run information.
    """
    return Path(run.job_name) / Dirnames.job_history / f"{start_time}_{run.run_id}"


def rebuild_storage_resources(run_config) -> dict[str, DataStorage]:
    """
    Rebuilds the output storages for the given context.

    Args:
        run_config (dict): The run configuration dictionary.

    Returns:
        dict[str, DataStorage]: A dictionary mapping storage names to their DataStorage instances.
    """
    storages = {}
    for key in run_config["resources"].keys():
        storage_config = run_config["resources"][key]["config"]
        storage_name_prefix = key.split("_")[0]
        data_path = get_joined_path(
            storage_config.get(f"{storage_name_prefix}_base_path", ""),
            [storage_config.get("sensor_id", ""), storage_config.get("experiment_id", "")],
        )
        storages[key] = create_data_storage(data_path)

    return storages


def store_in_yaml(output_storage: DataStorage, file_path: str, data: dict):
    """
    Saves a dictionary to a YAML file in the specified output storage.

    Args:
        output_storage (DataStorage): The output storage to save the YAML file.
        file_path (str): The file path for the YAML file.
        data (dict): The data to save in the YAML file.
    """
    with BytesIO() as buffer:
        with TextIOWrapper(buffer, encoding="utf-8", write_through=True) as f:
            yaml.dump(data, f)
            f.flush()
            buffer.seek(0)
            output_storage.put(file_path, buffer)


def get_run_record(context: RunStatusSensorContext, run: DagsterRun) -> RunRecord:
    """
    Retrieves the run record for the given Dagster run.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
        run (DagsterRun): The Dagster run to retrieve the record for.

    Returns:
        RunRecord: The run record for the specified Dagster run.

    Raises:
        ValueError: If no run record is found for the specified Dagster run.
    """
    instance = context.instance
    run_records = instance.get_run_records(
        filters=RunsFilter(run_ids=[run.run_id], job_name=run.job_name)
    )
    if not run_records or (isinstance(run_records, list) and len(run_records) == 0):
        raise ValueError(
            f"No run records found for run_id={run.run_id} and job_name={run.job_name}"
        )

    run_record = run_records[0] if isinstance(run_records, list) and run_records else run_records
    return run_record


def extract_run_timestamps(context: RunStatusSensorContext, run: DagsterRun) -> tuple[str, str]:
    """
    Extracts the start and stop timestamps from the Dagster run.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
        run (DagsterRun): The Dagster run to extract timestamps from.

    Returns:
        tuple[str, str]: The start and stop timestamps as formatted strings.
    """
    try:
        run_record = get_run_record(context, run)
        start_time = datetime.fromtimestamp(run_record.start_time).strftime("%Y%m%d_%H%M%S")
        stop_time = datetime.fromtimestamp(run_record.end_time).strftime("%Y%m%d_%H%M%S")
        return start_time, stop_time
    except ValueError:
        return None, None


def get_output_storage(storages: dict[str, DataStorage]) -> DataStorage:
    """
    Retrieves the output storage from the given storage resources.

    Args:
        storages (dict[str, DataStorage]): The storage resources.

    Returns:
        DataStorage: The output storage instance.
    """
    if "output_storage" not in storages:
        raise ValueError(
            "Output storage was not defined in the run config, aborting. "
            "For Job history storage, an output storage is required to save the job history."
        )
    return storages["output_storage"]


def store_job_history(context: RunStatusSensorContext):
    """
    Stores the job history for the given run context.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
    """
    run = context.dagster_run
    run_config = run.run_config or {}
    storages = rebuild_storage_resources(run_config)
    output_storage = get_output_storage(storages)

    tags = run.tags or {}
    user = tags.get("user") or tags.get("User") or getpass.getuser()
    parent_run_id = run.parent_run_id

    # Asset keys
    asset_keys = run.asset_selection or []
    asset_names = ["/".join(key.path) for key in asset_keys]

    start_time, stop_time = extract_run_timestamps(context, run)

    # Job history directory
    history_dir = get_history_path(run, start_time)

    job_history_file = history_dir / "job_history.yaml"
    config_yaml_file = history_dir / f"{run.job_name}.yaml"

    job_card = {
        "Job Name": run.job_name,
        "Job ID": run.run_id,
        "Status": run.status.value,
        "Start Time": start_time,
        "Stop Time": stop_time,
        "User": user,
        "Code Version": get_code_version(),
        "Tags": tags,
        "Parent Run ID": parent_run_id,
        "Storages": {key: str(value.base_path) for key, value in storages.items()},
        "Assets/ops": asset_names,
    }

    store_in_yaml(output_storage, job_history_file, job_card)
    store_in_yaml(output_storage, config_yaml_file, run_config)


def get_error_events(context: RunStatusSensorContext, run: DagsterRun) -> list[EventLogRecord]:
    """
    Retrieves the error events for the given run context.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
        run (DagsterRun): The Dagster run to retrieve error events for.

    Returns:
        list[EventLogRecord]: A list of error event records.
    """
    run_record = get_run_record(context, run)

    return context.instance.get_event_records(
        event_records_filter=EventRecordsFilter(
            DagsterEventType.STEP_FAILURE, after_timestamp=run_record.start_time
        )
    )


def store_error_message(context: RunStatusSensorContext):
    """
    Stores the error message for the given run context.

    Args:
        context (RunStatusSensorContext): The context for the run status sensor.
    """
    run = context.dagster_run
    run_config = run.run_config or {}
    output_storage = get_output_storage(rebuild_storage_resources(run_config))

    error_events = get_error_events(context, run)
    start_time, _ = extract_run_timestamps(context, run)
    error_file = get_history_path(run, start_time) / "error_details.yaml"

    error_dict = {}
    for index, error in enumerate(error_events):
        error_dict[f"error_{index}"] = {
            "run_id": error.run_id,
            "timestamp": datetime.fromtimestamp(error.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
            "asset_key": error.asset_key.path if error.asset_key else None,
            "partition_key": error.partition_key,
            "asset_event": str(error.asset_event) if error.asset_event else None,
            "event_type": str(error.event_type) if error.event_type else None,
            "event_log_entry": {
                "error_info": str(error.event_log_entry.error_info),
                "level": str(error.event_log_entry.level),
                "user_message": str(error.event_log_entry.user_message),
                "timestamp": datetime.fromtimestamp(error.event_log_entry.timestamp).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "run_id": error.event_log_entry.run_id,
                "step_key": str(error.event_log_entry.step_key)
                if error.event_log_entry.step_key
                else None,
                "job_name": str(error.event_log_entry.job_name)
                if error.event_log_entry.job_name
                else None,
                "dagster_event": str(error.event_log_entry.dagster_event)
                if error.event_log_entry.dagster_event
                else None,
            },
        }

    store_in_yaml(output_storage, error_file, {"error_events": error_dict})
