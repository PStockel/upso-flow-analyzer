"""Job definitions for dataset generation pipeline.

This module contains op-based job definitions for generating datasets from EMAT sensor data.
"""

from dagster import job
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.datasets.ops.get_normalization_params import (
    compute_normalization_parameters_op,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_dataset_op
from flowanalyzer.datasets.ops.reference import load_test_references_op


@job
def job_generate_dataset_ops():
    """Generate preprocessed datasets from EMAT sensor data.

    Collects sensor files, computes normalization parameters, preprocesses the data
    in batches, and loads reference data for test datasets. Supports concurrent
    execution with different configurations.
    """
    sensor_files = collect_sensor_files_op()
    normalization_params = compute_normalization_parameters_op(sensor_files)
    dataset_metadata = preprocess_dataset_op(sensor_files, normalization_params)
    load_test_references_op(dataset_metadata)
