"""
Function for triggering flowfeature pipelines/jobs from a sensor
(train and inference)
"""

import copy
import datetime
import logging
from zoneinfo import ZoneInfo

from dagster import DynamicPartitionsDefinition, RunRequest, SensorEvaluationContext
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
from flowanalyzer.flowregime.configs import ModelConfig
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.model.utils import get_model_from_class

flowfeature_sensor_partitions = DynamicPartitionsDefinition(name="flowfeature")


def flowfeature_job_sensor(
    context: SensorEvaluationContext,
    job_name: str,
    config_storage: DataStorage,
) -> list[RunRequest]:
    """
    Triggering of fr_flowfeature inference jobs from a sensor

    Args:
        context: Context of sensor execution
        job_name: Name of the job to trigger
        config_storage: Data storage holding the configuration files

    Returns:
        A list of run requests to trigger the flowstability job.
    """

    context.log.info(f"Sensor evaluation started | job={job_name}")

    partitions = {
        "slug_regime": (1, 60, 60 * 60),
        "slowslug_regime": (60, 60 * 60, 12 * 60 * 60),
        "trend_regime": (60 * 60, 48 * 60 * 60, 7 * 24 * 60 * 60),
    }

    job_configurations = load_job_configurations(
        logger=context.log,
        config_storage=config_storage,
        job_name=job_name,
    )

    job_configurations = convert_datetime_entries_to_str(job_configurations)
    active_runs = get_active_job_runs(context, job_name)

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
        job_config["ops"]["collect_datahandler_files_op"]["config"]["stop_time"] = (
            current_time.strftime("%Y-%m-%d %H:%M:%S")
        )

        sensor_files_config = EmatSensorFilesConfig(
            **job_config["ops"]["collect_datahandler_files_op"]["config"],
        )

        input_storage = get_storage_from_job_config(
            job_config, storage_name="datahandler_input_storage"
        )
        output_storage = get_storage_from_job_config(job_config, storage_name="output_storage")

        # Extract identifiers from job config
        sensor_id = job_config["resources"]["datahandler_input_storage"]["config"]["sensor_id"]
        experiment_id = job_config["resources"]["datahandler_input_storage"]["config"][
            "experiment_id"
        ]

        config = ModelConfig(**job_config["ops"]["load_flowfeature_model_op"]["config"])
        flow_feature_model: FlowFeatureModel = get_model_from_class(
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
            f" start_time={sensor_files_config.start_time}\n"
            f" stop_time={sensor_files_config.stop_time}\n"
            f" filter={sensor_files_config.filter_string}\n"
            f" extension={sensor_files_config.file_extension}"
        )

        input_timestamps = get_input_file_timestamps(
            storage=input_storage,
            start_time=datetime.datetime.strptime(
                sensor_files_config.start_time, "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=ZoneInfo("UTC")),
            stop_time=datetime.datetime.strptime(
                sensor_files_config.stop_time, "%Y-%m-%d %H:%M:%S"
            ).replace(tzinfo=ZoneInfo("UTC")),
            filter_str=sensor_files_config.filter_string,
            file_extension=sensor_files_config.file_extension,
            logger=context.log,
        )
        context.log.info(f"Input timestamps collected | count={len(input_timestamps)}")

        for partition_key, (
            period_of_interest_min,
            period_of_interest_max,
            timedelta_seconds,
        ) in partitions.items():
            run_start_time, run_stop_time = get_oldest_unprocessed_period(
                logger=context.log,
                input_timestamps=input_timestamps,
                output_storage=output_storage,
                job_name=job_name,
                run_id=flow_feature_model.run_id,
                timedelta_seconds=timedelta_seconds,
                data_tag=partition_key,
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

            context.instance.add_dynamic_partitions("flowfeature", [partition_key])
            feature_keys = (
                ["liquid_coverage", "flow_stability"]
                if partition_key == "slug_regime"
                else ["flow_stability"]
            )

            run_request = get_flowfeature_run_for_date_range(
                job_config=copy.deepcopy(job_config),
                start_time=run_start_time.strftime("%Y-%m-%d %H:%M:%S"),
                stop_time=run_stop_time.strftime("%Y-%m-%d %H:%M:%S"),
                period_of_interest_min=period_of_interest_min,
                period_of_interest_max=period_of_interest_max,
                partition_key=partition_key,
                feature_keys=feature_keys,
                job_name=job_name,
                data_tag=partition_key,
                logger=context.log,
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


def get_flowfeature_run_for_date_range(
    job_config: dict,
    start_time: str,
    stop_time: str,
    period_of_interest_min: str,
    period_of_interest_max: str,
    partition_key: str,
    feature_keys: str,
    job_name: str,
    data_tag: str,
    logger: logging.Logger,
) -> RunRequest:
    """
    Trigger a '62_job_flowfeature_inference' job with given config from given start
    time to given stop time. This method is based on 'get_run_for_date_range()' but
    also adds the fr_flowfeature config items.

    Args:
        job_config (dict): The configuration of the job to be triggered.
        start_time (str): The start time of data to be processed.
        stop_time (str): The stop time of data to be processed.
        period_of_interest_min (str): Start period of frequency analysis
        period_of_interest_max (str): Start period of frequency analysis
        partition_key (str): Partition key
        feature_keys (list[str]): List of feature keys that are evaluated, e.g.,
            items can be 'liquid_coverage' and/or 'flow_stability'.
        job_name (str): The name of the job to trigger.
        data_tag: String that labels the data.
        logger (logging.Logger): The logger to use.

    Returns:
        RunRequest: The run request for the triggered pipeline.
    """

    job_config["ops"]["predict_flowfeatures_op"]["config"]["period_of_interest_min"] = (
        period_of_interest_min
    )
    job_config["ops"]["predict_flowfeatures_op"]["config"]["period_of_interest_max"] = (
        period_of_interest_max
    )
    job_config["ops"]["predict_flowfeatures_op"]["config"]["feature_keys"] = feature_keys
    job_config["ops"]["predict_flowfeatures_op"]["config"]["data_tag"] = data_tag
    job_config["ops"]["predict_flowfeatures_op"]["config"]["log_feature_plots"] = False

    logger.info(f"Triggering {job_name} for window {start_time} - {stop_time}.")

    run_request = get_run_for_date_range(
        job_config=job_config,
        start_time=start_time,
        stop_time=stop_time,
        job_name=job_name,
        partition_key=partition_key,
    )

    return run_request
