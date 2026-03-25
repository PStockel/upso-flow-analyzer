"""Job definitions for dataset generation pipeline.

This module contains op-based job definitions for generating datasets from EMAT sensor data.
"""

from dagster import job
from flowanalyzer.data.ops.loading import collect_sensor_files_op
from flowanalyzer.datasets.ops.normalization import (
    compute_normalization_parameters_op,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_dataset_op
from flowanalyzer.datasets.ops.reference import load_mpfloop_reference_op, load_test_references_op
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.dataset_generation,
    description="Job to generate datasets for backbone training.",
)
def job_generate_dataset():
    """Generate preprocessed datasets from EMAT sensor data.

    Collects sensor files, computes normalization parameters, preprocesses the data
    in batches, and loads reference data for test datasets. Supports concurrent
    execution with different configurations.
    """
    sensor_files = collect_sensor_files_op()
    normalization_params = compute_normalization_parameters_op(sensor_files=sensor_files)
    dataset_metadata = preprocess_dataset_op(
        sensor_files=sensor_files, dataset_normalization_parameters=normalization_params
    )
    load_test_references_op(dataset_preprocessed=dataset_metadata)
    load_mpfloop_reference_op(sensor_files=sensor_files, dataset_preprocessed=dataset_metadata)
