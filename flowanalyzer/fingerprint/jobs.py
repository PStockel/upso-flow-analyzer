"""Job definitions for fingerprint pipeline.

This module contains op-based job definitions for fingerprint model fitting and inference.
"""

from dagster import job
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.fingerprint.ops.fitting import (
    fit_normalization_parameters_op,
    load_fingerprint_model_op,
    log_fingerprint_model_op,
    save_fitting_configs_op,
    train_fingerprint_model_op,
)


@job
def job_fingerprint_fitting_ops():
    """Fit fingerprint model parameters to EMAT sensor data.

    This job orchestrates the complete fingerprint fitting pipeline:
    1. Loads the base fingerprint model from MLflow
    2. Collects sensor files based on configuration
    3. Saves preprocessing configurations (cleaning, sampling, loading)
    4. Fits normalization parameters to preprocessed sensor data
    5. Trains the fingerprint model
    6. Logs the model and all artifacts to MLflow

    The job supports concurrent execution with different configurations.
    """
    # Load the base fingerprint model
    fp_model = load_fingerprint_model_op()

    # Collect sensor files
    sensor_files = collect_sensor_files_op()

    # Save preprocessing configs (depends on fp_model)
    loading_config, cleaning_config, sampling_config = save_fitting_configs_op(fp_model)

    # Fit normalization parameters (saved by decorator to MLflow)
    _ = fit_normalization_parameters_op(
        sensor_files,
        fp_model,
        loading_config=loading_config,
        cleaning_config=cleaning_config,
        sampling_config=sampling_config,
    )

    # Train the model
    trained_model = train_fingerprint_model_op(fp_model)

    # Log model to MLflow
    log_fingerprint_model_op(sensor_files, trained_model)
