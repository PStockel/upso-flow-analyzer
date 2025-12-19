"""Assets of data loading"""

from dagster import AssetExecutionContext, AssetOut, Output, multi_asset

from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.sensor.file import collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage


@multi_asset(
    required_resource_keys={"emat_input_storage", "set_configuration"},
    group_name="emat_sensor_files",
    outs={
        "sensor_files": AssetOut(),
        "sensor_files_config": AssetOut(),
    },
)
def get_sensor_files(
    context: AssetExecutionContext,
    config: EmatSensorFilesConfig,
):
    """Asset to collect EMAT sensor files that should be used to for dataset generation."""
    if context.resources.set_configuration:
        emat_sensor_files = []
        metadata = {"sensor_config_run": "true"}
    else:
        emat_input_storage: DataStorage = context.resources.emat_input_storage

        context.log.info(f"Looking for EMAT sensor data at {emat_input_storage.base_path}.")
        emat_sensor_files = collect_sensor_files(
            data_storage=emat_input_storage,
            start_time=config.start_time,
            stop_time=config.stop_time,
            filter_str=config.filter_string,
            file_extension=config.file_extension,
            logger=context.log,
        )
        metadata = {
            "num_files": len(emat_sensor_files),
            "start_time": config.start_time,
            "stop_time": config.stop_time,
        }
        context.log.info(
            f"Registered {len(emat_sensor_files)} files in {emat_input_storage.base_path}."
        )

    yield Output(emat_sensor_files, metadata=metadata, output_name="sensor_files")
    yield Output(config, output_name="sensor_files_config")
