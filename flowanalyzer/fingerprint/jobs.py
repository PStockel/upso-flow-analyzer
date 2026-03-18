"""Job definitions for fingerprint pipeline.

This module contains op-based job definitions for fingerprint model fitting and inference.
"""

from dagster import job
from flowanalyzer.automation.hooks import failure_hook_cleanup_job_run_folder
from flowanalyzer.automation.ops.sensor_ops import (
    empty_processed_files_op,
    save_sensor_configuration_op,
)
from flowanalyzer.data.ops.loading import collect_sensor_files_op
from flowanalyzer.fingerprint.ops.fitting import (
    fit_normalization_parameters_op,
    transfer_preprocessing_configs_op,
)
from flowanalyzer.fingerprint.ops.inference import (
    compute_fingerprints_op,
)
from flowanalyzer.fingerprint.ops.model_ops import (
    load_fingerprint_model_op,
    log_fingerprint_model_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    hooks={failure_hook_cleanup_job_run_folder},
    name=Jobnames.fingerprint_fitting,
    description="Job to fit normalization parameters for fingerprint model on new sensor data. ",
)
def job_fingerprint_fitting():
    """Fit normalization parameters for fingerprint model on new sensor data."""
    fp_model = load_fingerprint_model_op()
    sensor_files = collect_sensor_files_op()
    loading_config, cleaning_config, sampling_config = transfer_preprocessing_configs_op(
        fp_model=fp_model
    )

    _ = fit_normalization_parameters_op(
        sensor_files=sensor_files,
        fp_model=fp_model,
        loading_config=loading_config,
        cleaning_config=cleaning_config,
        sampling_config=sampling_config,
    )
    log_fingerprint_model_op(
        sensor_files=sensor_files,
        fp_model=fp_model,
    )


@job(
    hooks={failure_hook_cleanup_job_run_folder},
    name=Jobnames.fingerprint_inference,
    description="Job to compute fingerprints from EMAT sensor data using a fitted model. "
    "Supports sensor-triggered execution with different configurations running "
    "concurrently",
)
def job_fingerprint_inference():
    """Compute fingerprints from EMAT sensor data using a fitted model.

    This job supports sensor-triggered execution with different configurations
    (different sensors/experiments) running concurrently without race conditions.

    The job can be run in two modes:
    - **Configuration mode** (set_configuration=True): Saves job config for sensor use
    - **Inference mode** (set_configuration=False): Processes actual sensor data

    On failure, temporary run folders are cleaned up via failure hook.
    """
    save_sensor_configuration_op()
    empty_processed_files_op()

    # only running, if not in configuration mode - otherwise, these ops will be skipped via
    # conditional logic inside the ops themselves
    sensor_files = collect_sensor_files_op()
    fp_model = load_fingerprint_model_op()

    compute_fingerprints_op(
        sensor_files=sensor_files,
        fp_model=fp_model,
    )
