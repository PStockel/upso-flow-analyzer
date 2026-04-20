"""
Function for triggering fingerprint pipelines/jobs from a sensor
(train and inference)
"""

import datetime

from dagster import RunRequest, SensorEvaluationContext
from flowanalyzer.automation.utils import (
    convert_datetime_entries_to_str,
    get_active_job_runs,
    get_input_file_timestamps,
    get_oldest_unprocessed_period,
    get_run_for_date_range,
    get_storage_from_job_config,
    load_job_configurations,
)
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.configs import ModelConfig
from flowanalyzer.model.fingerprint.abstractfingerprintmodel import AbstractFingerprintModel
from flowanalyzer.model.utils import get_model_from_class


def fingerprint_job_sensor(
    context: SensorEvaluationContext,
    job_name: str,
    config_storage: DataStorage,
) -> list[RunRequest]:
    """
    Triggering of fingerprint inference jobs with given configurations.
    For each configuration, the sensor checks for new EMAT sensor files in the input storage
    between a start time (configuration) and current time. Processed time points are loaded from
    processed_files.json file in the output storage.
    If new files are found, the sensor triggers the fingerprint inference job for the oldest
    unprocessed hourly time window.

    Args:
        context: Context of sensor execution
        job_name: Name of the job to trigger
        config_storage: Data storage holding the configuration files

    Returns:
        A list of run requests to trigger the fingerprint job.
    """
    context.log.info(f"Sensor evaluation started | job={job_name}")

    job_configurations = load_job_configurations(
        logger=context.log,
        config_storage=config_storage,
        job_name=job_name,
    )

    job_configurations = convert_datetime_entries_to_str(job_configurations)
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

    for config_cnt, job_config in enumerate(job_configurations):
        job_config["ops"]["collect_sensor_files_op"]["config"]["stop_time"] = current_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        sensor_files_config = EmatSensorFilesConfig(
            **job_config["ops"]["collect_sensor_files_op"]["config"],
        )

        input_storage = get_storage_from_job_config(job_config, storage_name="emat_input_storage")
        output_storage = get_storage_from_job_config(job_config, storage_name="output_storage")

        # Extract identifiers from job config
        sensor_id = job_config["resources"]["emat_input_storage"]["config"]["sensor_id"]
        experiment_id = job_config["resources"]["emat_input_storage"]["config"]["experiment_id"]

        model_config = ModelConfig(**job_config["ops"]["load_fingerprint_model_op"]["config"])

        fingerprint_model: AbstractFingerprintModel = get_model_from_class(
            model_name=model_config.registered_model_name,
            run_id=model_config.run_id,
            version=model_config.version,
            alias=model_config.alias,
        )

        context.log.info(
            f"Processing configuration {config_cnt + 1}/{len(job_configurations)} | Configuration "
            f"details:\n"
            f" sensor_id={sensor_id}\n"
            f" experiment_id={experiment_id}\n"
            f" job={job_name}\n"
            f" start_time={sensor_files_config.start_time}\n"
            f" stop_time={sensor_files_config.stop_time}\n"
            f" filter={sensor_files_config.filter_string}\n"
            f" extension={sensor_files_config.file_extension}"
        )

        input_timestamps = get_input_file_timestamps(
            storage=input_storage,
            start_time=datetime.datetime.strptime(
                sensor_files_config.start_time, "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=datetime.UTC),
            stop_time=datetime.datetime.strptime(
                sensor_files_config.stop_time, "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=datetime.UTC),
            filter_str=sensor_files_config.filter_string,
            file_extension=sensor_files_config.file_extension,
            logger=context.log,
        )
        context.log.info(f"Input timestamps collected | count={len(input_timestamps)}")

        run_start_time, run_stop_time = get_oldest_unprocessed_period(
            logger=context.log,
            input_timestamps=input_timestamps,
            output_storage=output_storage,
            run_id=fingerprint_model.run_id,
            job_name=job_name,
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
        run_request = get_run_for_date_range(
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
