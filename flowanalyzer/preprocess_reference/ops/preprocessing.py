"""Ops for reference data preprocessing pipeline.

This module contains thin wrapper ops around business logic functions for preprocessing
reference data. Each op corresponds to a step in the reference preprocessing pipeline:
loading, aligning time, standardizing, filtering, calculating flow, segmenting, and saving.

The ops are designed to be chained together in a Dagster job to create an end-to-end
preprocessing workflow.
"""

import pandas as pd
from dagster._core.errors import DagsterInvalidPropertyError

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.reference import load_raw_reference_files, save_reference_data
from flowanalyzer.preprocess_reference.configs import (
    AlignTimeConfig,
    CalculateFlowConfig,
    CleanedReferenceOutputConfig,
    FilterConfig,
    LoadRawReferencesConfig,
    StandardizeConfig,
    WellFilterConfig,
)
from flowanalyzer.preprocess_reference.dataclasses import ReferenceDataGroup
from flowanalyzer.preprocess_reference.ops.aligntime import align_time_reference_data
from flowanalyzer.preprocess_reference.ops.calculateflow import calculate_flow
from flowanalyzer.preprocess_reference.ops.filter import filter_reference_data
from flowanalyzer.preprocess_reference.ops.segmentation import segment_wells
from flowanalyzer.preprocess_reference.ops.standardize import standardize_reference_data
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@op(required_resource_keys={"reference_storage"})
def load_raw_reference_op(
    context: OpExecutionContext,
    config: LoadRawReferencesConfig,
) -> dict[str, ReferenceDataGroup]:
    """Load raw reference data from storage.

    Wraps the load_raw_reference_files() function to load reference data from CSV,
    Excel, or other file formats into a dictionary of ReferenceDataGroup objects.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Configuration for loading raw reference files (filter, columns, etc.).

    Returns:
        Dictionary mapping reference names to ReferenceDataGroup objects containing
        the raw data and metadata.
    """
    reference_data = load_raw_reference_files(
        reference_storage=context.resources.reference_storage,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(reference_data)} reference data groups "
        f"with filter string '{config.filter_string}'"
    )
    return reference_data


@op
def align_time_reference_op(
    context: OpExecutionContext,
    reference_raw: dict[str, ReferenceDataGroup],
    config: AlignTimeConfig,
) -> dict[str, ReferenceDataGroup]:
    """Align raw reference data by time windowing and unix timestamp calculation.

    Wraps the align_time_reference_data() function to apply time windowing and
    compute Unix timestamps for each reference data group.

    Args:
        context: Dagster op execution context providing logging.
        reference_raw: Dictionary of raw reference data groups from load_raw_reference_op.
        config: Configuration for time alignment (time window, timezone).

    Returns:
        Dictionary of time-aligned reference data groups with unix timestamps.
    """
    context.log.info(f"Aligning raw reference data with parameters: {config}")
    reference_time_aligned = {
        name: align_time_reference_data(
            reference_group=group, align_time_config=config, logger=context.log
        )
        for name, group in reference_raw.items()
    }
    return reference_time_aligned


@op
def standardize_reference_op(
    context: OpExecutionContext,
    reference_time_aligned: dict[str, ReferenceDataGroup],
    config: StandardizeConfig,
) -> dict[str, ReferenceDataGroup]:
    """Standardize reference data (column names, units, cleaning).

    Wraps the standardize_reference_data() function to standardize column names,
    convert units, and clean redundant data.

    Args:
        context: Dagster op execution context providing logging.
        reference_time_aligned: Dictionary of time-aligned reference data groups.
        config: Configuration for standardization operations.

    Returns:
        Dictionary of standardized reference data groups.
    """
    context.log.info(f"Standardizing reference data with parameters: {config}")
    reference_standardized_data = {
        name: standardize_reference_data(
            reference_group=group, standardize_config=config, logger=context.log
        )
        for name, group in reference_time_aligned.items()
    }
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

    Returns:
        None
    """
    context.log.info(f"Saving reference data to storage with parameters: {config}")

    # Get job name from context if available, otherwise use default
    try:
        job_name = context.job_def.name
    except DagsterInvalidPropertyError as error:
        context.log.debug(f"Op invoked directly, using default job name: {error}")
        job_name = Jobnames.preprocess_reference_ops

    save_reference_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=reference_segmented,
        file_extension=config.file_extension,
        logger=context.log,
        sub_directory=Dirnames.cleaned_reference,
        job_name=job_name,
    )
    context.log.info("Reference data saved successfully.")
