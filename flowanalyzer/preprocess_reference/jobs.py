"""Job definitions for reference data preprocessing pipeline.

This module contains op-based job definitions for preprocessing reference data.
The job orchestrates a sequence of operations to load, standardize, filter,
calculate flow, segment, and save reference data.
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


@job
def job_preprocess_reference_ops():
    """Preprocess reference data through standardization, filtering, and segmentation.

    This job orchestrates a complete preprocessing pipeline for reference data:
    1. Load raw reference data from configured sources
    2. Align timestamps with time windowing and timezone handling
    3. Standardize column names and data types
    4. Filter invalid rows and columns
    5. Calculate flow rates from volume data
    6. Segment data into measurement periods
    7. Save processed reference data to storage

    The pipeline produces cleaned, segmented reference data suitable for
    use in flow analysis, training datasets, and validation workflows.

    Supports non-concurrent execution without sensor triggers.
    """
    raw_reference = load_raw_reference_op()
    aligned_reference = align_time_reference_op(raw_reference)
    standardized_reference = standardize_reference_op(aligned_reference)
    filtered_reference = filter_reference_op(standardized_reference)
    flow_calculated_reference = calculate_flow_op(filtered_reference)
    segmented_reference = segment_reference_op(flow_calculated_reference)
    save_reference_output_op(segmented_reference)
