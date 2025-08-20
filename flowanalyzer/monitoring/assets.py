"""Assets for monitoring and scheduling jobs."""

from dagster import AssetExecutionContext, asset

from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import store_in_json, store_in_yaml


@asset(
    required_resource_keys={"sensor_configuration_storage", "set_configuration", "empty_processed"},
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
        file_path = f"{context.job_name}.yaml"
        config_store = context.resources.sensor_configuration_storage

        config = context.run_config
        config["resources"]["set_configuration"]["config"]["set_config"] = False
        store_in_yaml(
            output_storage=config_store,
            file_path=file_path,
            data=config,
        )
        context.log.info(f"Saved job configuration to {file_path}")
    return True
