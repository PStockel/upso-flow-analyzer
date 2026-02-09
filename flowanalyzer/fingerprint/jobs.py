"""Job definitions for fingerprint pipeline.

This module contains op-based job definitions for fingerprint model fitting and inference.
"""

from dagster import job
from flowanalyzer.automation.hooks import failure_hook_cleanup_job_run_folder
from flowanalyzer.automation.ops.sensor_ops import load_sensor_configuration_op
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.fingerprint.ops.fitting import (
    fit_normalization_parameters_op,
    log_fingerprint_model_op,
    transfer_preprocessing_configs_op,
)
from flowanalyzer.fingerprint.ops.fitting import (
    load_fingerprint_model_op as load_fingerprint_model_for_fitting_op,
)
from flowanalyzer.fingerprint.ops.inference import (
    compute_fingerprints_op,
)
from flowanalyzer.fingerprint.ops.inference import (
    load_fingerprint_model_op as load_fingerprint_model_for_inference_op,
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
    fp_model = load_fingerprint_model_for_fitting_op()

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


@job(hooks={failure_hook_cleanup_job_run_folder})
def job_fingerprint_inference_ops():
    """Compute fingerprints from EMAT sensor data using a fitted model.

    This job performs fingerprint inference on new sensor data by:
    1. Loading/saving sensor configuration (if in configuration mode)
    2. Collecting sensor files based on time range and filter criteria
    3. Loading the fitted fingerprint model from MLflow
    4. Computing embeddings/fingerprints in batches
    5. Saving embeddings to HDF5 files in output storage
    6. Updating processed timestamps to avoid reprocessing

    This job supports sensor-triggered execution with different configurations
    (different sensors/experiments) running concurrently without race conditions.

    The job can be run in two modes:
    - **Configuration mode** (set_configuration=True): Saves job config for sensor use
    - **Inference mode** (set_configuration=False): Processes actual sensor data

    On failure, temporary run folders are cleaned up via failure hook.
    """
    # Step 1: Load or save sensor configuration
    _ = load_sensor_configuration_op()

    # Step 2: Collect sensor files
    sensor_files = collect_sensor_files_op()

    # Step 3: Load the fitted fingerprint model
    fp_model = load_fingerprint_model_for_inference_op()

    # Step 4: Compute and save fingerprints
    compute_fingerprints_op(sensor_files, fp_model)
