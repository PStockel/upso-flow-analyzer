"""Job definitions for fingerprint pipeline.

This module contains op-based job definitions for fingerprint model fitting and inference.
"""

from dagster import job
from flowanalyzer.automation.hooks import failure_hook_cleanup_job_run_folder
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.fingerprint.ops.fitting import (
    fit_normalization_parameters_op,
    load_fingerprint_model_op,
    log_fingerprint_model_op,
    transfer_preprocessing_configs_op,
)


@job(hooks={failure_hook_cleanup_job_run_folder})
def job_fingerprint_fitting_ops():
    """Fit normalization parameters for fingerprint model on new sensor data.

    This job adapts a pre-trained fingerprint model to new sensor data by:
    1. Loading the base fingerprint model from MLflow
    2. Collecting sensor files based on configuration
    3. Transferring preprocessing configs from base model (or using defaults)
    4. Fitting normalization parameters to the new sensor data
    5. Logging the model with updated normalization parameters to MLflow

    Note: This job does NOT train the model itself - it only fits preprocessing
    parameters (normalization stats) to new data while keeping the model frozen.

    The job supports concurrent execution with different configurations.
    On failure, temporary run folders are cleaned up via failure hook.
    """
    # Step 1: Load the base fingerprint model
    fp_model = load_fingerprint_model_op()

    # Step 2: Collect sensor files
    sensor_files = collect_sensor_files_op()

    # Step 3: Transfer preprocessing configs from base model to new run
    loading_config, cleaning_config, sampling_config = transfer_preprocessing_configs_op(fp_model)

    # Step 4: Fit normalization parameters on new sensor data
    _ = fit_normalization_parameters_op(
        sensor_files,
        fp_model,
        loading_config=loading_config,
        cleaning_config=cleaning_config,
        sampling_config=sampling_config,
    )

    # Step 5: Log model with updated normalization parameters
    log_fingerprint_model_op(sensor_files, fp_model)
