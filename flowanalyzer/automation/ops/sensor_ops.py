"""Shared ops for sensor-triggered automation operations.

This module contains ops for sensor-based job triggering, including configuration
management and processed files tracking. These ops are shared across multiple
sensor-triggered jobs (fingerprint inference, autocalibration inference, emlichheim inference).
"""

from dagster import OpExecutionContext, op
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import store_in_json, store_in_yaml


@op(
    required_resource_keys={
        "output_storage",
        "configuration_storage",
        "set_configuration",
        "empty_processed",
    }
)
def load_sensor_configuration_op(context: OpExecutionContext) -> bool:
    """Load or save sensor configuration for automated job triggers.

    This op handles two different modes:
    1. **Empty processed files** (when empty_processed=True): Clears the processed
       files list to allow reprocessing of all files.
    2. **Save configuration** (when set_configuration=True): Saves the current run
       configuration to a YAML file for future sensor-triggered runs.

    When neither mode is active, this op returns immediately (used during actual
    sensor-triggered inference runs where configuration is already loaded).

    Args:
        context: Dagster op execution context providing resources and logging.

    Returns:
        bool: True if configuration was saved or processed files were emptied,
              False otherwise (normal inference mode).

    Note:
        This op is shared across all sensor-triggered jobs in Phases 4, 6, and 12:
        - job_fingerprint_inference_ops
        - job_autocalibration_inference_ops
        - job_emlichheim_inference_ops
    """
    # Empty processed files if requested
    if context.resources.empty_processed:
        output_store: DataStorage = context.resources.output_storage
        file_path = f"{context.job_def.name}/{Filenames.processed_files_json}"
        store_in_json(
            output_storage=output_store,
            file_path=file_path,
            data=[],
        )
        context.log.info(f"Emptied processed files list in {file_path}")

    # Save configuration for sensor-triggered runs if requested
    if context.resources.set_configuration:
        config_store: DataStorage = context.resources.configuration_storage

        run_config = context.run_config
        # Disable set_configuration and empty_processed for future runs
        run_config["resources"]["set_configuration"]["config"]["save_as_sensor_config"] = False
        run_config["resources"]["empty_processed"]["config"]["empty_processed"] = False

        # Extract sensor and experiment IDs
        sensor_id = run_config["resources"]["output_storage"]["config"]["sensor_id"]
        experiment_id = run_config["resources"]["output_storage"]["config"]["experiment_id"]

        # Create configuration file path
        file_path = f"{context.job_def.name}_sen_{sensor_id}_exp_{experiment_id}.yaml"

        store_in_yaml(
            output_storage=config_store,
            file_path=file_path,
            data=dict(run_config),
        )
        context.log.info(f"Saved job configuration to {file_path}")
        return True

    # Normal inference mode - configuration already loaded by sensor
    return False
