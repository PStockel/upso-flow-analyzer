"""Common ops for sensor file collection.

This module contains shared ops used across multiple phases of the migration.
"""

from dagster import OpExecutionContext, op
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage


@op(required_resource_keys={"emat_input_storage"})
def collect_sensor_files_op(
    context: OpExecutionContext,
    config: EmatSensorFilesConfig,
) -> list[EmatSensorDataFile]:
    """Collect EMAT sensor files based on time range and filters.

    This op wraps the collect_sensor_files function and is used across multiple
    phases (1, 3, 4, 11, 12, 13, 15) to gather sensor files for processing.

    Args:
        context: Dagster execution context with resources.
        config: Configuration specifying time range, filters, and file extension.

    Returns:
        List of collected EmatSensorDataFile objects sorted by timestamp.

    Raises:
        FileNotFoundError: If no files are found matching the criteria.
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
