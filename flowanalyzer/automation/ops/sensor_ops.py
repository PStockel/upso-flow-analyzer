"""Shared ops for sensor-triggered automation operations.

This module contains ops for sensor-based job triggering, including configuration
management and processed files tracking. These ops are shared across multiple
sensor-triggered jobs (fingerprint inference, autocalibration inference, emlichheim inference).
"""

import copy
from pathlib import Path

import polars as pl

from dagster import OpExecutionContext, op
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Filenames
from flowanalyzer.utils.storeutils import store_in_yaml


@op(required_resource_keys={"output_storage", "empty_processed"})
def empty_processed_files_op(context: OpExecutionContext) -> None:
    """Clear processed files table to allow reprocessing of sensor data.

    Shared op that empties the processed files parquet table, which tracks which
    sensor files have already been processed by the job. Clearing this table
    allows all files to be reprocessed from the start.

    Typical use case: When you want to reprocess historical data with new model
    parameters or after fixing a bug in the processing pipeline.

    Args:
        context: Dagster op execution context providing resources and logging.

    Note:
        This is a shared op used by the following sensor-triggered inference jobs:
        - job_fingerprint_inference (fingerprint)
        - job_autocalibration_inference (autocalibration)
        - job_emlichheim_inference (emlichheim)
        - job_preprocess_field_process_data (reference data preprocessing)
    """
    if context.resources.empty_processed:
        output_store: DataStorage = context.resources.output_storage
        file_path = Path(context.job_name, Filenames.processed_files_table)

        # Create empty DataFrame with correct schema
        empty_df = pl.DataFrame(
            schema={
                "file_timestamp": pl.Datetime(time_zone="UTC"),
                "filename": pl.Utf8,
                "model_run_id": pl.Utf8,
                "processed_at": pl.Datetime(time_zone="UTC"),
            }
        )

        # Write empty parquet file
        with output_store.open_write_stream(file_path) as file:
            empty_df.write_parquet(file)

        context.log.info(f"Emptied processed files table | file_path={file_path}")
    else:
        context.log.info("Skipping empty processed files (not requested)")


@op(required_resource_keys={"configuration_storage", "set_configuration", "output_storage"})
def save_sensor_configuration_op(context: OpExecutionContext) -> None:
    """Save current job configuration for sensor-triggered runs.

    Shared op that saves the current run configuration to a YAML file in the
    configuration storage when set_configuration=True. This saved configuration
    will be used by sensors to trigger future inference runs automatically.

    The configuration is modified before saving:
    - set_configuration is set to False (to prevent recursive config saving)
    - empty_processed is set to False (to prevent automatic list clearing)

    Configuration file naming: {job_name}_sen_{sensor_id}_exp_{experiment_id}.yaml

    Args:
        context: Dagster op execution context providing resources and logging.

    Note:
        This is a shared op used by the following sensor-triggered inference jobs:
        - job_fingerprint_inference (fingerprint)
        - job_autocalibration_inference (autocalibration)
        - job_emlichheim_inference (emlichheim)

    Warning:
        When set_configuration=True, the job should NOT perform actual inference work.
        This mode is ONLY for saving the sensor configuration. Other ops should skip
        their processing when set_configuration=True.
    """
    if context.resources.set_configuration:
        config_store: DataStorage = context.resources.configuration_storage

        run_config = copy.deepcopy(context.run_config)

        # Disable set_configuration and empty_processed for sensor configurations to avoid
        # accidentally saving config or emptying processed files on sensor-triggered runs
        run_config["resources"]["set_configuration"]["config"]["save_as_sensor_config"] = False
        run_config["resources"]["empty_processed"]["config"]["empty_processed"] = False

        # Extract sensor and experiment IDs for file naming
        if "output_storage" in run_config["resources"]:
            sensor_id = run_config["resources"]["output_storage"]["config"]["sensor_id"]
            experiment_id = run_config["resources"]["output_storage"]["config"]["experiment_id"]
            # Create configuration file path
            file_path = f"{context.job_def.name}_sen_{sensor_id}_exp_{experiment_id}.yaml"
        elif "reference_output_storage" in run_config["resources"]:
            field_id = run_config["resources"]["reference_output_storage"]["config"]["field_id"]
            subfolder = run_config["resources"]["reference_output_storage"]["config"]["subfolder"]
            # Create configuration file path
            file_path = f"{context.job_def.name}_field_{field_id}_exp_{subfolder}.yaml"

        store_in_yaml(
            output_storage=config_store,
            file_path=file_path,
            data=dict(run_config),
        )
        context.log.info(f"Saved job configuration to {file_path}")
    else:
        context.log.info("Skipping configuration save (normal inference mode)")
