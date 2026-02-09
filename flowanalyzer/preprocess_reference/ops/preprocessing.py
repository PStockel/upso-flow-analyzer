"""Op definitions for reference data preprocessing pipeline.

This module contains op-based definitions for loading, normalizing, filtering,
calculating flow, segmenting, aligning time, and saving reference data.
Each op represents a single step in the preprocessing pipeline and wraps existing
business logic from the preprocess_reference module.
"""

import logging
from pathlib import Path

import pandas as pd

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.reference import (
    load_raw_reference_files,
    save_reference_data,
)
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
from flowanalyzer.utils.filenames import Dirnames


@op(required_resource_keys={"reference_storage"})
def load_raw_reference_op(
    context: OpExecutionContext,
    config: LoadRawReferencesConfig,
) -> dict[str, ReferenceDataGroup]:
    """Load raw reference data from file (CSV, Excel, etc.) into a dictionary of DataFrames.

    This op loads reference data files from storage using the provided configuration,
    filtering by file extension and filter string patterns.

    Args:
        context: Dagster op execution context with access to resources and logging.
        config: Configuration specifying file paths, column mappings, and units.

    Returns:
        Dictionary mapping reference names to ReferenceDataGroup objects containing
        DataFrames and unit information.

    Raises:
        FileNotFoundError: If no reference files are found matching the configuration.
    """
    reference_data = load_raw_reference_files(
        reference_storage=context.resources.reference_storage,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(reference_data)} reference data from "
        f"{Path(*[context.resources.reference_storage.base_path])!s} "
        f"with filter string {config.filter_string}."
    )
    return reference_data


@op
def align_time_reference_op(
    context: OpExecutionContext,
    raw_reference: dict[str, ReferenceDataGroup],
    config: AlignTimeConfig,
) -> dict[str, ReferenceDataGroup]:
    """Align raw reference data by time windowing and computing unix timestamps.

    This op processes time alignment for reference data including selecting data
    within a specified time window and computing Unix timestamps with timezone handling.

    Args:
        context: Dagster op execution context with access to logging.
        raw_reference: Dictionary of raw ReferenceDataGroup objects to process.
        config: Configuration for time windowing and timestamp computation.

    Returns:
        Dictionary mapping reference names to time-aligned ReferenceDataGroup objects.
    """
    context.log.info(f"Aligning raw reference data with parameters: {config}")
    reference_time_aligned = {
        name: align_time_reference_data(
            reference_group=group,
            align_time_config=config,
            logger=context.log,
        )
        for name, group in raw_reference.items()
    }
    return reference_time_aligned


@op
def standardize_reference_op(
    context: OpExecutionContext,
    aligned_reference: dict[str, ReferenceDataGroup],
) -> dict[str, ReferenceDataGroup]:
    """Standardize reference data (optional, applied uniformly).

    This op standardizes column names, types, and structure of reference data.
    If no operations are configured, data is returned unchanged.

    Args:
        context: Dagster op execution context with access to logging.
        aligned_reference: Dictionary of time-aligned ReferenceDataGroup objects.

    Returns:
        Dictionary mapping reference names to standardized ReferenceDataGroup objects.
    """
    config = StandardizeConfig()
    context.log.info(f"Standardizing reference data with parameters: {config}")
    reference_standardized_data = {
        name: standardize_reference_data(
            reference_group=group,
            standardize_config=config,
            logger=context.log,
        )
        for name, group in aligned_reference.items()
    }
    return reference_standardized_data


@op
def filter_reference_op(
    context: OpExecutionContext,
    standardized_reference: dict[str, ReferenceDataGroup],
) -> dict[str, ReferenceDataGroup]:
    """Filter standardized reference data (optional).

    This op removes invalid rows and columns based on configured criteria.
    If no operations are configured, data is returned unchanged.

    Args:
        context: Dagster op execution context with access to logging.
        standardized_reference: Dictionary of standardized ReferenceDataGroup objects.

    Returns:
        Dictionary mapping reference names to filtered ReferenceDataGroup objects.
    """
    config = FilterConfig()
    context.log.info(f"Filtering reference data with parameters: {config}")
    reference_filtered_data = {
        name: filter_reference_data(
            reference_group=group,
            filter_config=config,
            logger=context.log,
        )
        for name, group in standardized_reference.items()
    }
    return reference_filtered_data


@op
def calculate_flow_op(
    context: OpExecutionContext,
    filtered_reference: dict[str, ReferenceDataGroup],
) -> dict[str, pd.DataFrame]:
    """Calculate flow rate from volume data and interpolate missing values.

    This op computes flow rate per second from volume data and handles
    interpolation of missing values. If no operations are configured,
    data is returned unchanged.

    Args:
        context: Dagster op execution context with access to logging.
        filtered_reference: Dictionary of filtered ReferenceDataGroup objects.

    Returns:
        Dictionary mapping reference names to DataFrames with computed flow rates.
    """
    config = CalculateFlowConfig()
    context.log.info(f"Calculating flow rate for reference data with parameters: {config}")
    reference_flow_calculated = {
        name: calculate_flow(
            reference_group=group,
            calculate_flow_config=config,
            logger=context.log,
        )
        for name, group in filtered_reference.items()
    }
    return reference_flow_calculated


@op(required_resource_keys={"reference_output_storage"})
def segment_reference_op(
    context: OpExecutionContext,
    flow_calculated_reference: dict[str, pd.DataFrame],
    config: WellFilterConfig,
) -> dict[str, pd.DataFrame]:
    """Segment reference data by filtering wells based on minimum data points.

    This op splits reference data into segments based on timestamp clustering
    and time differences to identify distinct measurement periods.

    Args:
        context: Dagster op execution context with access to resources and logging.
        flow_calculated_reference: Dictionary of DataFrames with calculated flow rates.
        config: Configuration for well filtering and timestamp clustering.

    Returns:
        Dictionary mapping reference names to segmented DataFrames.
    """
    context.log.info(f"Filtering wells with parameters: {config}")

    reference_segmented = segment_wells(
        reference_data=flow_calculated_reference,
        timestamp_maxdiff=config.timestamp_maxdiff,
        timestamp_clusterdiff=config.timestamp_clusterdiff,
    )

    return reference_segmented


@op(required_resource_keys={"reference_output_storage"})
def save_reference_output_op(
    context: OpExecutionContext,
    segmented_reference: dict[str, pd.DataFrame],
    config: CleanedReferenceOutputConfig,
) -> None:
    """Save processed reference data to storage.

    This op saves the final segmented and processed reference data to storage
    with the specified file format and location.

    Args:
        context: Dagster op execution context with access to resources and logging.
        segmented_reference: Dictionary of segmented DataFrames to save.
        config: Configuration specifying output format and options.

    Raises:
        IOError: If the output storage is inaccessible or write fails.
    """
    context.log.info(f"Saving grouped reference data to storage with parameters: {config}")
    save_reference_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=segmented_reference,
        file_extension=config.file_extension,
        logger=context.log,
        sub_directory=Dirnames.cleaned_reference,
        job_name=context.job_name,
    )
    context.log.info("Reference data saved successfully.")
