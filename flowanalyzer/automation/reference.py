"""Module for autocalibration dagster sensors"""

import datetime

from dagster import SensorEvaluationContext
from flowanalyzer.automation.utils import (
    convert_datetime_entries_to_str,
    get_active_job_runs,
    get_input_file_timestamps,
    get_oldest_unprocessed_period,
    get_processdata_run_for_date_range,
    get_storage_from_job_config,
    load_job_configurations,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.configs import LoadRawProcessDataConfig
from flowanalyzer.utils.filenames import Jobnames


def preprocess_process_data_job_sensor(
    context: SensorEvaluationContext,
    config_storage: DataStorage,
    job_name: str = Jobnames.preprocess_field_process_data,
):
    """
    Triggering of preprocess process data jobs from a sensor

    Args:
        context: Context of sensor execution
        config_storage: Data storage holding the configuration files
        job_name: Name of the job to trigger

    Returns:
        A list of run requests to trigger the preprocess field process data job.
    """
    context.log.info(f"Sensor evaluation started | job={job_name}")

    job_configurations = load_job_configurations(
        logger=context.log,
        config_storage=config_storage,
        job_name=job_name,
    )
    job_configurations = convert_datetime_entries_to_str(data=job_configurations)
    active_runs = get_active_job_runs(context=context, job_name=job_name)

    if active_runs and len(active_runs) >= len(job_configurations):
        context.log.info(
            f"RunRequest Slot evaluation - Invalid (active run number >= the number of configs) | "
            f"active_runs={len(active_runs)} configurations={len(job_configurations)}"
        )
        return []

    context.log.info(
        f"RunRequest Slot evaluation - Valid (active runs < configs) | active_runs="
        f"{len(active_runs)} "
        f"configurations={len(job_configurations)}"
    )

    current_time = datetime.datetime.now(tz=datetime.UTC)
    run_requests = []

    for i, job_config in enumerate(job_configurations):
        job_config["ops"]["load_raw_process_data_op"]["config"]["stop_time"] = (
            current_time.strftime("%Y-%m-%d %H:%M:%S")
        )
        sensor_config = LoadRawProcessDataConfig(
            **job_config["ops"]["load_raw_process_data_op"]["config"],
        )

        output_storage = get_storage_from_job_config(
            job_config=job_config, storage_name="reference_output_storage"
        )

        input_storage = get_storage_from_job_config(
            job_config=job_config, storage_name="reference_storage"
        )

        # Extract identifiers from job config
        field_id = job_config["resources"]["reference_output_storage"]["config"]["field_id"]
        # Extract identifiers from job config
        input_subfolder = job_config["resources"]["reference_storage"]["config"]["subfolder"]

        if not sensor_config.start_time:
            sensor_config.start_time = "2025-01-01 00:00:00"

        context.log.info(
            f"Processing configuration {i + 1}/{len(job_configurations)} | Configuration "
            f"details:\n"
            f" field_id={field_id}\n"
            f" input_subfolder={input_subfolder}\n"
            f" job={job_name}\n"
            f" start_time={sensor_config.start_time}\n"
            f" stop_time={sensor_config.stop_time}\n"
            f" filter={sensor_config.filter_string}\n"
            f" extension={sensor_config.file_extension}\n"
            f" time_format={sensor_config.time_format}"
        )

        input_timestamps = get_input_file_timestamps(
            storage=input_storage,
            sub_dir="",
            start_time=datetime.datetime.strptime(
                sensor_config.start_time, "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=datetime.UTC),
            stop_time=datetime.datetime.strptime(
                sensor_config.stop_time, "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=datetime.UTC),
            filter_str=sensor_config.filter_string,
            file_extension=sensor_config.file_extension,
            time_format=sensor_config.time_format,
            logger=context.log,
        )
        context.log.info(f"Input timestamps collected | count={len(input_timestamps)}")

        run_start_time, run_stop_time = get_oldest_unprocessed_period(
            input_timestamps=input_timestamps,
            output_storage=output_storage,
            job_name=job_name,
            logger=context.log,
            timedelta_seconds=3600 * 24,
        )

        if not run_start_time:
            context.log.info("No unprocessed time windows found | Skipping configuration")
            continue
        if run_stop_time > current_time:
            context.log.info(
                f"Time window to process exceeds current time | current_time={current_time}\n"
                f"window_start={run_start_time}\n"
                f"window_stop={run_stop_time}\n"
            )
            continue

        run_request = get_processdata_run_for_date_range(
            job_config=job_config,
            start_time=run_start_time.strftime("%Y-%m-%d %H:%M:%S"),
            stop_time=run_stop_time.strftime("%Y-%m-%d %H:%M:%S"),
            job_name=job_name,
        )
        context.log.info(
            f"RunRequest created | job={job_name} "
            f"run_start_time={run_start_time} run_stop_time={run_stop_time}"
        )

        run_requests.append(run_request)

    context.log.info(
        f"Sensor evaluation completed | job={job_name} run_requests={len(run_requests)}"
    )
    return run_requests
