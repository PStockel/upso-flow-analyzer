"""Job definitions for gaslift preprocessing pipeline.

This module contains op-based job definitions for preprocessing gaslift reference data.
The pipeline loads raw gaslift data, aligns it by time, and saves the processed output.
"""

from dagster import job
from flowanalyzer.preprocess_gaslift.ops.preprocessing import (
    align_time_gaslift_op,
    load_raw_gaslift_op,
    save_gaslift_output_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.preprocess_gaslift_ops,
    description="Job to preprocess gaslift reference data.",
)
def job_preprocess_gaslift_ops():
    """Preprocess gaslift reference data from raw files.

    Pipeline steps:
    1. Load raw gaslift data from CSV/Excel files
    2. Align by time windowing and compute unix timestamps
    3. Save processed data to cleaned_gaslift directory

    This job supports concurrent execution with different configurations
    since it is op-based rather than asset-based.
    """
    gaslift_raw = load_raw_gaslift_op()
    gaslift_time_aligned = align_time_gaslift_op(gaslift_raw=gaslift_raw)
    save_gaslift_output_op(gaslift_time_aligned=gaslift_time_aligned)
