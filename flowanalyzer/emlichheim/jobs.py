"""Job definitions for Emlichheim doppler extraction pipeline.

This module contains op-based job definitions for Emlichheim noise cleaning
model fitting and doppler signal extraction.
"""

from dagster import job
from flowanalyzer.automation.hooks import failure_hook_cleanup_job_run_folder
from flowanalyzer.automation.ops.sensor_ops import (
    empty_processed_files_op,
    save_sensor_configuration_op,
)
from flowanalyzer.data.ops.loading import collect_sensor_files_op
from flowanalyzer.emlichheim.ops.fitting import (
    fit_noise_cleaning_model_op,
    log_noise_cleaning_model_op,
)
from flowanalyzer.emlichheim.ops.inference import (
    load_noise_cleaning_model_op,
    process_doppler_signals_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.emlichheim_fitting,
    description="Job to fit noise cleaning transfer function for Emlichheim doppler extraction.",
)
def job_emlichheim_fitting():
    """Fit and log Emlichheim noise cleaning transfer function.

    This job collects sensor files, fits the noise cleaning model using
    transfer function learning, and logs the trained model to MLflow for
    future doppler extraction tasks.
    """
    sensor_files = collect_sensor_files_op()
    fitted_model = fit_noise_cleaning_model_op(sensor_files=sensor_files)
    log_noise_cleaning_model_op(model=fitted_model)


@job(
    hooks={failure_hook_cleanup_job_run_folder},
    name=Jobnames.emlichheim_inference,
    description="Job to extract features from EMAT doppler sensor data using noise cleaning model.",
)
def job_emlichheim_inference() -> None:
    """Emlichheim inference op-based job for sensor-triggered execution.

    This job processes EMAT sensor files using a pre-trained noise cleaning
    model to compute flow velocities from doppler signals. It supports
    sensor-triggered execution with different configurations running
    concurrently without race conditions.

    The job can be run in two modes:
    - **Configuration mode** (set_configuration=True): Saves job config for sensor use
    - **Inference mode** (set_configuration=False): Processes actual sensor data

    On failure, temporary run folders are cleaned up via failure hook.
    """
    save_sensor_configuration_op()
    empty_processed_files_op()
    sensor_files = collect_sensor_files_op()
    noise_cleaning_model = load_noise_cleaning_model_op()
    process_doppler_signals_op(
        sensor_files=sensor_files,
        noise_cleaning_model=noise_cleaning_model,
    )
