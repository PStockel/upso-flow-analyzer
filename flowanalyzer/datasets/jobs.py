"""Job definitions for dataset generation pipeline."""

from dagster import job
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.datasets.ops.generation import (
    compute_normalization_parameters_op,
    load_test_references_op,
    preprocess_dataset_op,
)


@job
def job_generate_dataset_ops():
    """Op-based job for generating datasets from EMAT sensor files.

    This job performs the following steps:
    1. Collect sensor files based on time range and filters
    2. Compute normalization parameters from a sample of the data
    3. Preprocess all sensor files applying normalization
    4. Load test reference data if processing a test dataset

    The job requires the following resources:
    - emat_input_storage: Storage for input EMAT sensor files
    - dataset_storage: Storage for output datasets
    - dataset_pipeline_config: Configuration for preprocessing pipeline
    - reference_output_storage: Storage for reference data

    Configuration:
    - Use DatasetGenerationOpConfig in run config to specify sensor files,
      batch settings, and test reference settings.
    """
    sensor_files = collect_sensor_files_op()
    normalization_params = compute_normalization_parameters_op(sensor_files)
    dataset_metadata = preprocess_dataset_op(
        sensor_files=sensor_files,
        normalization_parameters=normalization_params,
    )
    load_test_references_op(dataset_metadata)
