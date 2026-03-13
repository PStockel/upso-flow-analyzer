"""Job definitions for reference data preprocessing pipeline.

This module contains op-based job definitions for preprocessing reference data.
The job chains together ops for loading, aligning, standardizing, filtering,
calculating flow rates, segmenting, and saving reference data.
"""

from dagster import job
from flowanalyzer.reference.ops.preprocess_gaslift import (
    align_time_gaslift_op,
    load_raw_gaslift_op,
    save_gaslift_output_op,
)
from flowanalyzer.reference.ops.preprocess_welltest import (
    align_time_welltest_op,
    load_raw_welltest_op,
    save_welltest_output_op,
    standardize_welltest_op,
)
from flowanalyzer.reference.ops.preprocessing import (
    align_time_reference_op,
    calculate_flow_op,
    filter_reference_op,
    load_raw_reference_op,
    save_reference_output_op,
    segment_reference_op,
    standardize_reference_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.preprocess_reference,
    description="Job to preprocess reference data from raw files to cleaned output",
)
def job_preprocess_reference():
    """Preprocess reference data using ops.

    This job orchestrates the complete reference data preprocessing pipeline:
    1. Load raw reference files from storage
    2. Align time (windowing, unix timestamps)
    3. Standardize data (column names, units, cleaning)
    4. Filter data (remove unwanted columns/rows)
    5. Calculate flow rates from volume data
    6. Segment data into wells/periods
    7. Save processed data to output storage

    The job uses resources for input/output storage and runs all ops sequentially
    in the order defined above.
    """
    raw_data = load_raw_reference_op()
    time_aligned = align_time_reference_op(reference_raw=raw_data)
    standardized = standardize_reference_op(reference_time_aligned=time_aligned)
    filtered = filter_reference_op(reference_standardized=standardized)
    flow_calculated = calculate_flow_op(reference_filtered=filtered)
    segmented = segment_reference_op(reference_flow_calculated=flow_calculated)
    save_reference_output_op(reference_segmented=segmented)


@job(
    name=Jobnames.preprocess_gaslift,
    description="Job to preprocess gaslift reference data.",
)
def job_preprocess_gaslift():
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


@job(
    name=Jobnames.preprocess_gaslift,
    description="Job to preprocess welltest reference data.",
)
def job_preprocess_welltest():
    """Preprocess welltest reference data from raw files.

    Pipeline steps:
    1. Load raw gaslift data from CSV/Excel files
    2. Align by time windowing and compute unix timestamps
    3. Save processed data to cleaned_gaslift directory

    This job supports concurrent execution with different configurations
    since it is op-based rather than asset-based.
    """
    raw_data = load_raw_welltest_op()
    time_aligned = align_time_welltest_op(reference_raw=raw_data)
    standardized = standardize_welltest_op(reference_time_aligned=time_aligned)
    save_welltest_output_op(reference_standardized=standardized)
