"""Job definitions for reference data preprocessing pipeline.

This module contains op-based job definitions for preprocessing reference data.
The job chains together ops for loading, aligning, standardizing, filtering,
calculating flow rates, segmenting, and saving reference data.
"""

from dagster import job
from flowanalyzer.preprocess_reference.ops.preprocessing import (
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
    name=Jobnames.preprocess_reference_ops,
    description="Op-based job to preprocess reference data from raw files to cleaned output",
)
def job_preprocess_reference_ops():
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
