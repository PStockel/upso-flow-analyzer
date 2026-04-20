"""Module for emlichheim dagster sensors"""

from datetime import datetime
from zoneinfo import ZoneInfo

from dagster import SensorEvaluationContext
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
from flowanalyzer.emlichheim.configs import ModelConfig
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.filenames import Jobnames


def emlichheim_job_sensor(
    context: SensorEvaluationContext,
    config_storage: DataStorage,
    job_name: str = Jobnames.emlichheim_inference,
):
    """
    Triggering of emlichheim inference jobs from a sensor.

    Args:
        context: Context of sensor execution
        config_storage: Data storage holding the configuration files
        job_name: Name of the job to trigger.

    Returns:
        A list of run requests to trigger the emlichheim inference job.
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

    current_time = datetime.now(tz=ZoneInfo("UTC"))
    run_requests = []
    for config_cnt, job_config in enumerate(job_configurations):
        job_config["ops"]["collect_sensor_files_op"]["config"]["stop_time"] = current_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        sensor_config = EmatSensorFilesConfig(
            **job_config["ops"]["collect_sensor_files_op"]["config"],
        )

        # TODO(André): This assumes the input storage config to be EmatInputStorageConfig
        input_storage = get_storage_from_job_config(
            job_config=job_config, storage_name="emat_input_storage"
        )
        output_storage = get_storage_from_job_config(
            job_config=job_config, storage_name="output_storage"
        )

        # Extract identifiers from job config
        sensor_id = job_config["resources"]["emat_input_storage"]["config"]["sensor_id"]
        experiment_id = job_config["resources"]["emat_input_storage"]["config"]["experiment_id"]

        config = ModelConfig(**job_config["ops"]["load_noise_cleaning_model_op"]["config"])
        transfer_model: EmlichheimNoiseCleaningModel = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
            logger=context.log,
        )

        context.log.info(
            f"Processing configuration {config_cnt + 1}/{len(job_configurations)} | Configuration "
            f"details:\n"
            f" sensor_id={sensor_id}\n"
            f" experiment_id={experiment_id}\n"
            f" job={job_name}\n"
            f" start_time={sensor_config.start_time}\n"
            f" stop_time={sensor_config.stop_time}\n"
            f" filter={sensor_config.filter_string}\n"
            f" extension={sensor_config.file_extension}"
        )

        input_timestamps = get_input_file_timestamps(
            storage=input_storage,
            start_time=datetime.strptime(sensor_config.start_time, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=ZoneInfo("UTC")
            ),
            stop_time=datetime.strptime(sensor_config.stop_time, "%Y-%m-%d %H:%M:%S").replace(
                tzinfo=ZoneInfo("UTC")
            ),
            filter_str=sensor_config.filter_string,
            file_extension=sensor_config.file_extension,
            logger=context.log,
        )
        context.log.info(f"Input timestamps collected | count={len(input_timestamps)}")

        # (TODO André): If the sensor is offline for one hour, we might miss
        # processing of some hours here. Implement a more robust way of
        # tracking unprocessed hours.

        run_start_time, run_stop_time = get_oldest_unprocessed_period(
            input_timestamps=input_timestamps,
            output_storage=output_storage,
            job_name=job_name,
            run_id=transfer_model.run_id,
            logger=context.log,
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
