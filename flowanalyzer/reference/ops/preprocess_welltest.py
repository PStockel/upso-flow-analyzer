"""Ops for well test report preprocessing pipeline.

This module contains thin wrapper ops around business logic functions for preprocessing
reference data. Each op corresponds to a step in the reference preprocessing pipeline:
loading, aligning time, standardizing, filtering, calculating flow, segmenting, and saving.

The ops are designed to be chained together in a Dagster job to create an end-to-end
preprocessing workflow.
"""

import pandas as pd
from dagster._core.errors import DagsterInvalidPropertyError

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.reference import (
    load_raw_welltest_files,
    save_reference_data,
    save_welltest_data,
)
from flowanalyzer.reference.configs import (
    AlignTimeConfig,
    CalculateFlowConfig,
    CleanedReferenceOutputConfig,
    FilterConfig,
    LoadRawWellTestConfig,
    WellFilterConfig,
    WellTestUnitConversionConfig,
)
from flowanalyzer.reference.core.aligntime import align_time_reference_data
from flowanalyzer.reference.core.calculateflow import calculate_flow
from flowanalyzer.reference.core.dataclasses import ReferenceDataGroup
from flowanalyzer.reference.core.filter import filter_reference_data
from flowanalyzer.reference.core.segmentation import segment_wells
from flowanalyzer.reference.core.standardize import (
    combine_meters_welltest_data,
    unit_conversion_welltest_data,
)
from flowanalyzer.utils.filenames import Dirnames


@op(required_resource_keys={"reference_storage"})
def load_raw_welltest_op(
    context: OpExecutionContext,
    config: LoadRawWellTestConfig,
) -> pd.DataFrame:
    """Load raw well test data from storage.

    Wraps the load_raw_welltest_files() function to load well test data from CSV,
    Excel, or other file formats into a pandas DataFrame.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Configuration for loading raw well test files (filter, columns, etc.).

    Returns:
        pandas DataFrame containing the raw well test data.
    """
    welltest_data = load_raw_welltest_files(
        reference_storage=context.resources.reference_storage,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(welltest_data)} well test data groups "
        f"with filter string '{config.filter_string}'"
    )
    return welltest_data


@op
def align_time_welltest_op(
    context: OpExecutionContext,
    reference_raw: pd.DataFrame,
    config: AlignTimeConfig,
) -> pd.DataFrame:
    """Align raw reference data by time windowing and unix timestamp calculation.

    Wraps the align_time_reference_data() function to apply time windowing and
    compute Unix timestamps for each reference data group.

    Args:
        context: Dagster op execution context providing logging.
        reference_raw: Raw well test data as a pandas DataFrame.
        config: Configuration for time alignment (time window, timezone).

    Returns:
        DataFrame of time-aligned well test data with unix timestamps.
    """
    context.log.info(f"Aligning raw reference data with parameters: {config}")
    reference_time_aligned = align_time_reference_data(
        reference_data=reference_raw, align_time_config=config, logger=context.log
    )
    return reference_time_aligned


@op
def standardize_welltest_op(
    context: OpExecutionContext,
    reference_time_aligned: pd.DataFrame,
    config: WellTestUnitConversionConfig,
) -> pd.DataFrame:
    """Standardize reference data (column names, units, cleaning).

    Wraps the standardize_reference_data() function to standardize column names,
    convert units, and clean redundant data.

    Args:
        context: Dagster op execution context providing logging.
        reference_time_aligned: DataFrame of time-aligned well test data.
        config: Configuration for standardization operations.

    Returns:
        DataFrame of standardized well test data.
    """
    context.log.info(f"Standardizing reference data with parameters: {config}")
    reference_standardized_data = unit_conversion_welltest_data(
        reference_data=reference_time_aligned, standardize_config=config, logger=context.log
    )

    reference_standardized_data = combine_meters_welltest_data(
        reference_data=reference_standardized_data, logger=context.log
    )

    return reference_standardized_data


@op
def filter_reference_op(
    context: OpExecutionContext,
    reference_standardized: dict[str, ReferenceDataGroup],
    config: FilterConfig,
) -> dict[str, ReferenceDataGroup]:
    """Filter standardized reference data by columns and attributes.

    Wraps the filter_reference_data() function to filter out unwanted columns
    and rows based on configured criteria.

    Args:
        context: Dagster op execution context providing logging.
        reference_standardized: Dictionary of standardized reference data groups.
        config: Configuration for filtering operations.

    Returns:
        Dictionary of filtered reference data groups.
    """
    context.log.info(f"Filtering reference data with parameters: {config}")
    reference_filtered_data = {
        name: filter_reference_data(reference_group=group, filter_config=config, logger=context.log)
        for name, group in reference_standardized.items()
    }
    return reference_filtered_data


@op
def calculate_flow_op(
    context: OpExecutionContext,
    reference_filtered: dict[str, ReferenceDataGroup],
    config: CalculateFlowConfig,
) -> dict[str, pd.DataFrame]:
    """Calculate flow rate from volume data and interpolate missing values.

    Wraps the calculate_flow() function to compute flow rates from cumulative
    volume data and optionally interpolate missing values.

    Args:
        context: Dagster op execution context providing logging.
        reference_filtered: Dictionary of filtered reference data groups.
        config: Configuration for flow calculation and interpolation.

    Returns:
        Dictionary mapping reference names to DataFrames with calculated flow rates.
    """
    context.log.info(f"Calculating flow rate for reference data with parameters: {config}")
    reference_flow_calculated = {
        name: calculate_flow(
            reference_group=group, calculate_flow_config=config, logger=context.log
        )
        for name, group in reference_filtered.items()
    }
    return reference_flow_calculated


@op
def segment_reference_op(
    context: OpExecutionContext,
    reference_flow_calculated: dict[str, pd.DataFrame],
    config: WellFilterConfig,
) -> dict[str, pd.DataFrame]:
    """Segment reference data into groups based on timestamp clustering.

    Wraps the segment_wells() function to split reference data into segments
    based on timestamp gaps, useful for handling data from multiple wells or periods.

    Args:
        context: Dagster op execution context providing logging.
        reference_flow_calculated: Dictionary of DataFrames with calculated flow rates.
        config: Configuration for well filtering/segmentation (timestamp thresholds).

    Returns:
        Dictionary of segmented reference DataFrames.
    """
    context.log.info(f"Segmenting wells with parameters: {config}")

    reference_segmented = segment_wells(
        reference_data=reference_flow_calculated,
        timestamp_maxdiff=config.timestamp_maxdiff,
        timestamp_clusterdiff=config.timestamp_clusterdiff,
    )

    return reference_segmented


@op(required_resource_keys={"reference_output_storage"})
def save_reference_output_op(
    context: OpExecutionContext,
    reference_segmented: dict[str, pd.DataFrame],
    config: CleanedReferenceOutputConfig,
) -> None:
    """Save processed reference data to storage.

    Wraps the save_reference_data() function to save the final processed
    reference data to the configured output storage location.

    Args:
        context: Dagster op execution context providing resources and logging.
        reference_segmented: Dictionary of segmented reference DataFrames to save.
        config: Configuration for output format and storage.

    """
    context.log.info(f"Saving reference data to storage with parameters: {config}")

    # Get job_name if available (not available during direct op invocation in tests)
    try:
        job_name = context.job_name
    except DagsterInvalidPropertyError:
        job_name = ""

    save_reference_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=reference_segmented,
        file_extension=config.file_extension,
        logger=context.log,
        sub_directory=Dirnames.cleaned_reference,
        job_name=job_name,
    )
    context.log.info("Reference data saved successfully.")


@op(required_resource_keys={"reference_output_storage"})
def save_welltest_output_op(
    context: OpExecutionContext,
    reference_standardized: pd.DataFrame,
    config: CleanedReferenceOutputConfig,
) -> None:
    """Save processed welltest data to storage.

    Wraps the save_welltest_data() function to save the final processed
    welltest data to the configured output storage location.

    Args:
        context: Dagster op execution context providing resources and logging.
        reference_segmented: Dictionary of segmented reference DataFrames to save.
        config: Configuration for output format and storage.

    """
    context.log.info(f"Saving welltest data to storage with parameters: {config}")

    # Get job_name if available (not available during direct op invocation in tests)
    try:
        job_name = context.job_name
    except DagsterInvalidPropertyError:
        job_name = ""

    save_welltest_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=reference_standardized,
        file_extension=config.file_extension,
        logger=context.log,
        sub_directory=Dirnames.cleaned_welltest,
        job_name=job_name,
    )
    context.log.info("Reference data saved successfully.")
