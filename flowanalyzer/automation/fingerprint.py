"""
Function for triggering fingerprint pipelines/jobs from a sensor
(train and inference)
"""

from datetime import datetime

from dagster import RunRequest, SensorEvaluationContext

from flowanalyzer.automation.scheduling import (
    check_for_active_runs,
    collect_unprocessed_files,
    load_job_configurations,
    trigger_pipeline_for_window,
)
from flowanalyzer.data.configs import LoadEmatSensorDataConfig
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path


def fingerprint_job_sensor(
    context: SensorEvaluationContext, job_name: str, config_store: DataStorage
) -> list[RunRequest]:
    """
    Triggering of fingerprint pipelines/jobs from a sensor (train and inference)
    Args:
        context (SensorEvaluationContext): The sensor evaluation context.
        job_name (str): The name of the job to trigger.
        input_store (DataStorage): The input data storage.
        output_store (DataStorage): The output data storage.
        config_store (DataStorage): The configuration data storage.

    Returns:
        list[RunRequest]: A list of run requests to trigger the fingerprint job.
    """

    stop_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    run_requests = []
    job_configurations = load_job_configurations(
        context=context, config_storage=config_store, job_name=job_name
    )

    for job_config in job_configurations:
        job_config["ops"]["load_emat_sensor_files"]["config"]["stop_time"] = stop_time

        sensor_config = LoadEmatSensorDataConfig(
            **job_config["ops"]["load_emat_sensor_files"]["config"]
        )

        resource_config = job_config["resources"]["input_storage"]["config"]

        data_path = get_joined_path(
            resource_config["input_base_path"],
            [
                resource_config["sensor_id"],
                resource_config["subfolder"],
                resource_config["experiment_id"],
            ]
            if resource_config.get("subfolder")
            else [resource_config["sensor_id"], resource_config["experiment_id"]],
        )

        input_storage = create_data_storage(data_path)

        resource_config = job_config["resources"]["output_storage"]["config"]
        data_path = get_joined_path(
            resource_config["output_base_path"],
            [resource_config["sensor_id"], resource_config["experiment_id"]],
        )

        output_storage = create_data_storage(data_path)

        new_files = collect_unprocessed_files(
            context=context,
            input_storage=input_storage,
            output_storage=output_storage,
            sensor_config=sensor_config,
            job_name=job_name,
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
            return []

        # Trigger only the oldest new window
        if new_windows:
            run_request = trigger_pipeline_for_window(context, job_name, new_windows[0], job_config)
            run_requests.append(run_request)
        else:
            context.log.info(
                f"No new windows to process for {job_name} between "
                f"{sensor_config.start_time} and {sensor_config.stop_time}"
            )

    return run_requests
