"""Job definitions for reference data preprocessing pipeline.

This module contains op-based job definitions for preprocessing reference data.
The job chains together ops for loading, aligning, standardizing, filtering,
calculating flow rates, segmenting, and saving reference data.
"""

from dagster import job
from flowanalyzer.automation.ops.sensor_ops import (
    empty_processed_files_op,
    save_sensor_configuration_op,
)
from flowanalyzer.reference.ops.field import load_field_mapping_op
from flowanalyzer.reference.ops.gaslift_data import (
    extract_gaslift_op,
    save_gaslift_output_op,
    standardize_gaslift_op,
)
from flowanalyzer.reference.ops.process_data import (
    align_time_process_data_op,
    load_raw_process_data_op,
    log_processed_files_op,
)
from flowanalyzer.reference.ops.reference_data import (
    assign_wells_to_reference_op,
    calculate_flow_op,
    extract_reference_op,
    save_reference_output_op,
    standardize_reference_op,
)
from flowanalyzer.reference.ops.welltest import (
    align_time_welltest_op,
    calculate_welltest_op,
    combine_and_save_welltest_output_op,
    load_raw_welltest_op,
    standardize_welltest_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.preprocess_field_process_data,
    description="Job to preprocess reference data from raw files to cleaned output",
)
def job_preprocess_field_process_data():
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

    empty_processed_files_op()
    save_sensor_configuration_op()

    # Load field mapping configuration for use in multiple ops
    field_mapping = load_field_mapping_op()

    # Load raw process data and align time
    raw_data, process_data_files = load_raw_process_data_op(field_mapping=field_mapping)
    time_aligned = align_time_process_data_op(
        process_data_raw=raw_data, field_mapping=field_mapping
    )

    # Calculate welltest data from process data and update existing welltest
    welltest = calculate_welltest_op(
        timealigned_process_data=time_aligned, field_mapping=field_mapping
    )
    standardized = standardize_welltest_op(welltest=welltest)
    combined_welltest = combine_and_save_welltest_output_op(
        welltest_standardized=standardized, field_mapping=field_mapping
    )

    # Extract reference data, standardize, calculate flows, assign wells, and save output
    reference = extract_reference_op(
        process_data=time_aligned,
        field_mapping=field_mapping,
    )
    standardized_reference = standardize_reference_op(
        reference_data=reference, field_mapping=field_mapping
    )
    reference_with_flows = calculate_flow_op(reference_data=standardized_reference)
    reference_well_assigned = assign_wells_to_reference_op(
        reference_data=reference_with_flows, field_mapping=field_mapping, welltest=combined_welltest
    )
    saved_reference = save_reference_output_op(
        reference_data=reference_well_assigned, field_mapping=field_mapping
    )

    # Process gaslift data in parallel with reference data since it is independent
    gaslift = extract_gaslift_op(process_data=time_aligned, field_mapping=field_mapping)
    standardized_gaslift = standardize_gaslift_op(gaslift_data=gaslift, field_mapping=field_mapping)
    save_gaslift = save_gaslift_output_op(
        gaslift_data=standardized_gaslift, field_mapping=field_mapping
    )

    log_processed_files_op(
        process_data_files=process_data_files,
        saved_reference_data=saved_reference,
        saved_gaslift_data=save_gaslift,
    )


@job(
    name=Jobnames.preprocess_welltest,
    description="Job to preprocess welltest reference data.",
)
def job_preprocess_welltest():
    """Preprocess welltest reference data from raw files.

    Pipeline steps:
    1. Load raw welltest data from CSV/Excel files
    2. Align by time windowing and compute unix timestamps
    3. Standardize data (column names, units, cleaning)
    4. Save processed data to cleaned_welltest directory

    This job supports concurrent execution with different configurations
    since it is op-based rather than asset-based.
    """
    field_mapping = load_field_mapping_op()
    welltest = load_raw_welltest_op(field_mapping=field_mapping)
    time_aligned = align_time_welltest_op(welltest=welltest)
    standardized = standardize_welltest_op(welltest=time_aligned)
    _ = combine_and_save_welltest_output_op(
        welltest_standardized=standardized, field_mapping=field_mapping
    )
