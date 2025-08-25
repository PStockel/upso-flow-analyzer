"""Assets for monitoring and scheduling jobs."""

from dagster import AssetExecutionContext, asset

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import load_from_json, store_in_json, store_in_yaml


@asset(
    required_resource_keys={
        "output_storage",
        "configuration_storage",
        "set_configuration",
        "empty_processed",
    },
    group_name="scheduling",
)
def saved_sensor_configuration(context: AssetExecutionContext) -> bool:
    """Asset to save configuration yaml."""

    if context.resources.empty_processed:
        output_store = context.resources.output_storage
        file_path = f"{context.job_name}/{Filenames.processed_files_json}"
        store_in_json(
            output_storage=output_store,
            file_path=file_path,
            data=[],
        )
        context.log.info(f"Emptied processed files list in {file_path}")

    if context.resources.set_configuration:
        config_store = context.resources.configuration_storage
        file_path = f"{context.job_name}.yaml"

        config = context.run_config
        config["resources"]["set_configuration"]["config"]["set_config"] = False
        config["resources"]["empty_processed"]["config"]["empty_processed"] = False
        store_in_yaml(
            output_storage=config_store,
            file_path=file_path,
            data=config,
        )
        context.log.info(f"Saved job configuration to {file_path}")
    return True


@asset(
    required_resource_keys={"set_configuration", "output_storage"},
    group_name="scheduling",
)
def processed_files_list(
    context: AssetExecutionContext,
    emat_sensor_files: list[EmatSensorDataFile],
) -> bool:
    """
    Asset to save the processed files in a file.
    """
    if not context.resources.set_configuration:
        # Load processed windows
        output_store = context.resources.output_storage

        processed_file_path = f"{context.job_name}/{Filenames.processed_files_json}"
        if output_store.exists(processed_file_path):
            processed_files = load_from_json(output_store, processed_file_path)
        else:
            context.log.warning(f"Processed files file not found: {processed_file_path}")
            processed_files = []

        for file in emat_sensor_files:
            processed_files.append(file.dt_timestamp.strftime("%Y-%m-%d %H:%M:%S"))
        store_in_json(output_store, processed_file_path, processed_files)
    return True
