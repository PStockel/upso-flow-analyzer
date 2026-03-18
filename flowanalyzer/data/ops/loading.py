"""Shared ops for data loading operations."""

from dagster import OpExecutionContext, op
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage


@op(required_resource_keys={"emat_input_storage", "set_configuration"})
def collect_sensor_files_op(
    context: OpExecutionContext,
    config: EmatSensorFilesConfig,
) -> list[EmatSensorDataFile]:
    """Collect EMAT sensor files based on configuration.

    Shared op used across multiple jobs for loading sensor files from storage.
    Collects files based on time range, filter string, and file extension criteria.
    When in configuration mode (set_configuration=True), returns an empty list
    to avoid unnecessary file system operations.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Configuration specifying time range, filter string, and file extension.

    Returns:
        List of EmatSensorDataFile objects matching the configuration criteria.
        Returns empty list when set_configuration=True.

    Raises:
        FileNotFoundError: If no files match the specified criteria (in normal mode).

    Note:
        This is a shared op used by the following jobs:
        - job_generate_dataset (datasets)
        - job_fingerprint_fitting, job_fingerprint_inference (fingerprint)
        - job_emlichheim_fitting, job_emlichheim_inference (emlichheim)
        - job_fp_model_export_onnx (export)
        - job_datahandler_emulation (features)

        When set_configuration=True, this op skips file collection since the job
        is being run only to save the sensor configuration, not to process data.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping sensor file collection (configuration mode)")
        return []

    emat_input_storage: DataStorage = context.resources.emat_input_storage

    context.log.info(f"Looking for EMAT sensor data at {emat_input_storage.base_path}.")
    sensor_files = collect_sensor_files(
        data_storage=emat_input_storage,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=context.log,
    )

    context.log.info(
        f"Collected {len(sensor_files)} sensor files from {emat_input_storage.base_path} "
        f"between {config.start_time} and {config.stop_time}."
    )

    return sensor_files
