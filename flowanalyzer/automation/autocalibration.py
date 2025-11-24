"""Module for autocalibration dagster sensors"""

import logging
from datetime import datetime, timezone
from pathlib import Path

from dagster import RunRequest, SensorEvaluationContext

from flowanalyzer.automation.utils import (
    convert_datetime_entries_to_str,
    get_active_job_runs,
    get_oldest_unprocessed_hour,
    get_output_storage_from_job_config,
    load_job_configurations,
)
from flowanalyzer.data.configs import LoadEmbeddingsConfig
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Jobnames


def autocalibration_job_sensor(
    context: SensorEvaluationContext,
    config_storage: DataStorage,
    job_name: str = Jobnames.autocalibration_inference,
):
    """
    Triggering of autocalibration inference jobs from a sensor

    Args:
        context: Context of sensor execution
        config_storage: Data storage holding the configuration files
        job_name: Name of the job to trigger

    Returns:
        A list of run requests to trigger the autocalibration inference job.
    """
    job_configurations = load_job_configurations(
        logger=context.log,
        config_storage=config_storage,
        job_name=job_name,
    )
    job_configurations = convert_datetime_entries_to_str(data=job_configurations)
    active_runs = get_active_job_runs(context=context, job_name=job_name)
    if active_runs and len(active_runs) >= len(job_configurations):
        context.log.info(
            f"Found {len(active_runs)} active runs, which"
            f"exceeds active run limit of {len(job_configurations)}."
            f"(number of saved sensor configurations) for this sensor."
            f"Waiting for empty run queue.",
        )
        return []

    current_time = datetime.now(tz=timezone.utc)
    run_requests = []
    for job_config in job_configurations:
        job_config["ops"]["ac_get_embedding_files"]["config"]["stop_time"] = current_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        sensor_config = LoadEmbeddingsConfig(
            **job_config["ops"]["ac_get_embedding_files"]["config"],
        )

        output_storage = get_output_storage_from_job_config(job_config=job_config)
        sub_directory = Path(
            *[
                Jobnames.fingerprint_inference,
                Dirnames.embedding
                if sensor_config.use_full_embeddings
                else Dirnames.embedding_postprocessed,
            ],
        )
        all_sensor_embedding_files = collect_sensor_files(
            data_storage=output_storage,
            sub_directory=sub_directory,
            start_time=sensor_config.start_time,
            stop_time=sensor_config.stop_time,
            filter_str=sensor_config.filter_string,
            file_extension=sensor_config.file_extension,
            logger=context.log,
        )

        run_start_time, run_stop_time = get_oldest_unprocessed_hour(
            input_files=all_sensor_embedding_files,
            output_storage=output_storage,
            job_name=job_name,
            logger=context.log,
        )

        if not run_start_time:
            context.log.info(
                f"No new windows to process for {job_name} between "
                f"{sensor_config.start_time} and {sensor_config.stop_time}",
            )
            continue
        if run_stop_time > current_time:
            context.log.info(
                f"Time window for {job_name} exceeds current time."
                f"Waiting for new files before processing."
                f"({run_start_time = }, {run_stop_time = }), {current_time = }",
            )
            continue

        run_request = trigger_autocal_inference_job_from_start_time(
            job_config=job_config,
            start_time=run_start_time.strftime("%Y-%m-%d %H:%M:%S"),
            stop_time=run_stop_time.strftime("%Y-%m-%d %H:%M:%S"),
            job_name=job_name,
            logger=context.log,
        )
        run_requests.append(run_request)

    return run_requests


def trigger_autocal_inference_job_from_start_time(
    job_config: dict,
    start_time: str,
    stop_time: str,
    job_name: str,
    logger: logging.Logger,
) -> RunRequest:
    """
    Trigger an autocalibration inference job with given config from given start time to given stop
    time.

    Args:
        job_config (dict): The configuration of the job to be triggered.
        start_time (str): The start time of data to be processed.
        stop_time (str): The stop time of data to be processed.
        job_name (str): The name of the job to trigger.
        logger (logging.Logger): The logger to use.
    Returns:
        RunRequest: The run request for the triggered pipeline.
    """
    job_config["ops"]["ac_get_embedding_files"]["config"]["start_time"] = start_time
    job_config["ops"]["ac_get_embedding_files"]["config"]["stop_time"] = stop_time

    logger.info(f"Triggering {job_name} for window {start_time} - {stop_time}.")
    return RunRequest(run_config=job_config)
