"""
Assets for the reference data preprocessing pipeline.

This module defines a sequence of Dagster assets for loading, normalizing, filtering, interpolating,
grouping, and saving reference data. Each asset represents a step in the preprocessing pipeline and
is designed to be modular and configurable via resource parameters. The pipeline operates on
dictionaries of pandas DataFrames, supporting flexible multi-table workflows for reference datasets.

Assets:
    - reference_raw: Loads reference data from file(s) into DataFrames.
    - reference_time_aligned: Aligns the loaded data by time windowing and adding unix timestamps.
    - reference_standardized: Optionally standardizes the loaded data.
    - reference_filtered: Optionally filters the standardized data.
    - reference_flow_calculated: Optionally calculates flow rate from volume data and interpolates.
    - reference_grouped: Optionally groups the interpolated data.
    - reference_output: Saves the processed data to storage.
"""

from pathlib import Path

import pandas as pd

from dagster import AssetExecutionContext, asset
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
from flowanalyzer.utils.filenames import Dirnames


@asset(
    group_name="Preprocessing_Reference",
    required_resource_keys={"reference_storage"},
)
def reference_raw(
    context: AssetExecutionContext,
    config: LoadRawReferencesConfig,
) -> dict[str, ReferenceDataGroup]:
    """
    Load reference data from file (CSV, Excel, etc.) into a dictionary of DataFrames.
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


@asset(group_name="Preprocessing_Reference")
def reference_time_aligned(
    context: AssetExecutionContext,
    reference_raw: dict[str, ReferenceDataGroup],
    config: AlignTimeConfig,
) -> dict[str, ReferenceDataGroup]:
    """
    Align raw reference data by time windowing, and calculating unix timestamps.
    """
    context.log.info(f"Aligning raw reference data with parameters: {config}")
    reference_time_aligned = {
        name: align_time_reference_data(
            reference_group=group, align_time_config=config, logger=context.log
        )
        for name, group in reference_raw.items()
    }
    return reference_time_aligned


@asset(group_name="Preprocessing_Reference")
def reference_standardized(
    context: AssetExecutionContext,
    reference_time_aligned: dict[str, ReferenceDataGroup],
) -> dict[str, ReferenceDataGroup]:
    """
    Standardize reference data (optional).
    If no operations are provided, return raw data unchanged.
    """
    config = StandardizeConfig()
    context.log.info(f"Standardizing reference data with parameters: {config}")
    reference_standardized_data = {
        name: standardize_reference_data(
            reference_group=group, standardize_config=config, logger=context.log
        )
        for name, group in reference_time_aligned.items()
    }
    return reference_standardized_data


@asset(group_name="Preprocessing_Reference")
def reference_filtered(
    context: AssetExecutionContext,
    reference_standardized: dict[str, ReferenceDataGroup],
) -> dict[str, ReferenceDataGroup]:
    """
    Filter standardized reference data (optional).
    If no operations are provided, return standardized data unchanged.
    """
    config = FilterConfig()
    context.log.info(f"Filtering reference data with parameters: {config}")
    reference_filtered_data = {
        name: filter_reference_data(reference_group=group, filter_config=config, logger=context.log)
        for name, group in reference_standardized.items()
    }
    return reference_filtered_data


@asset(group_name="Preprocessing_Reference")
def reference_flow_calculated(
    context: AssetExecutionContext,
    reference_filtered: dict[str, ReferenceDataGroup],
) -> dict[str, pd.DataFrame]:
    """
    Calculate flow rate for filtered reference data and interpolating missing values.
    If no operations are provided, return filtered data unchanged.
    """
    config = CalculateFlowConfig()
    context.log.info(f"Calculating flow rate for reference data with parameters: {config}")
    reference_flow_calculated = {
        name: calculate_flow(
            reference_group=group, calculate_flow_config=config, logger=context.log
        )
        for name, group in reference_filtered.items()
    }
    return reference_flow_calculated


@asset(required_resource_keys={"reference_output_storage"}, group_name="Preprocessing_Reference")
def reference_segmented(
    context: AssetExecutionContext,
    reference_flow_calculated: dict[str, pd.DataFrame],
    config: WellFilterConfig,
) -> dict[str, pd.DataFrame]:
    """
    Split interpolated reference dataframe into multiple dictionary of DataFrames.
    If no operations are provided, return interpolated data unchanged.
    """
    context.log.info(f"Filtering wells with parameters: {config}")

    reference_segmented = segment_wells(
        reference_data=reference_flow_calculated,
        timestamp_maxdiff=config.timestamp_maxdiff,
        timestamp_clusterdiff=config.timestamp_clusterdiff,
    )

    return reference_segmented


@asset(
    required_resource_keys={"reference_output_storage"},
    group_name="Preprocessing_Reference",
)
def reference_output(
    context: AssetExecutionContext,
    reference_segmented: dict[str, pd.DataFrame],
    config: CleanedReferenceOutputConfig,
) -> None:
    """
    Save grouped reference data to storage.
    """
    context.log.info(f"Saving grouped reference data to storage with parameters: {config}")
    save_reference_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=reference_segmented,
        file_extension=config.file_extension,
        logger=context.log,
        sub_directory=Dirnames.cleaned_reference,
        job_name=context.job_name,
    )
    context.log.info("Reference data saved successfully.")
