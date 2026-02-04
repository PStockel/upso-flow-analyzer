"""Shared ops for data loading operations."""

from dagster import OpExecutionContext, op
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage


@op(required_resource_keys={"emat_input_storage"})
def collect_sensor_files_op(
    context: OpExecutionContext,
    config: EmatSensorFilesConfig,
) -> list[EmatSensorDataFile]:
    """Collect EMAT sensor files based on configuration.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Configuration specifying time range, filter string, and file extension.

    Returns:
        List of EmatSensorDataFile objects matching the configuration criteria.

    Raises:
        FileNotFoundError: If no files match the specified criteria.
    """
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
