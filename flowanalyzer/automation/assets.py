"""Module for automation / sensor related assets."""

from dagster import AssetExecutionContext, asset
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import store_in_json, store_in_yaml


@asset(
    required_resource_keys={
        "output_storage",
        "configuration_storage",
        "set_configuration",
        "empty_processed",
    },
    group_name="scheduling",
)
def sensor_configuration(context: AssetExecutionContext) -> bool:
    """Asset to save configuration yaml."""

    if context.resources.empty_processed:
        output_store = context.resources.output_storage
        file_path = f"{context.job_name}/{Filenames.processed_files_json}"
        store_in_json(
            output_storage=output_store,
            file_path=file_path,
            data={"default": []},
        )
        context.log.info(f"Emptied processed files list in {file_path}")

    if context.resources.set_configuration:
        config_store = context.resources.configuration_storage

        config = context.run_config
        config["resources"]["set_configuration"]["config"]["save_as_sensor_config"] = False
        config["resources"]["empty_processed"]["config"]["empty_processed"] = False

        sensor_id = config["resources"]["output_storage"]["config"]["sensor_id"]
        experiment_id = config["resources"]["output_storage"]["config"]["experiment_id"]

        file_path = f"{context.job_name}_sen_{sensor_id}_exp_{experiment_id}.yaml"

        store_in_yaml(
            output_storage=config_store,
            file_path=file_path,
            data=dict(config),
        )
        context.log.info(f"Saved job configuration to {file_path}")
    return True
