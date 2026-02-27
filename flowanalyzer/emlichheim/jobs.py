"""Job definitions for Emlichheim doppler extraction pipeline.

This module contains op-based job definitions for Emlichheim noise cleaning
model fitting and doppler signal extraction.
"""

from dagster import job
from flowanalyzer.data.ops.loading import collect_sensor_files_op
from flowanalyzer.emlichheim.ops.fitting import (
    fit_noise_cleaning_model_op,
    log_noise_cleaning_model_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.emlichheim_fitting_ops,
    description="Job to fit noise cleaning transfer function for Emlichheim doppler extraction.",
)
def job_emlichheim_fitting_ops():
    """Fit and log Emlichheim noise cleaning transfer function.

    This job collects sensor files, fits the noise cleaning model using
    transfer function learning, and logs the trained model to MLflow for
    future doppler extraction tasks.
    """
    sensor_files = collect_sensor_files_op()
    fitted_model = fit_noise_cleaning_model_op(sensor_files=sensor_files)
    log_noise_cleaning_model_op(model=fitted_model)
