"""
Assets for the reference data preprocessing pipeline.

This module defines a sequence of Dagster assets for loading, normalizing, filtering, interpolating,
grouping, and saving reference data. Each asset represents a step in the preprocessing pipeline and
is designed to be modular and configurable via resource parameters. The pipeline operates on
dictionaries of pandas DataFrames, supporting flexible multi-table workflows for reference datasets.

Assets:
    - reference_raw: Loads reference data from file(s) into DataFrames.
    - reference_standardized: Optionally standardizes the loaded data.
    - reference_filtered: Optionally filters the standardized data.
    - reference_interpolated: Optionally interpolates the filtered data.
    - reference_grouped: Optionally groups the interpolated data.
    - reference_output: Saves the processed data to storage.
"""

from pathlib import Path

import pandas as pd
from dagster import AssetExecutionContext, asset

from flowanalyzer.data.separator.reference import load_reference_files, save_reference_data
from flowanalyzer.preprocess_reference.configs import (
    FilterConfig,
    GroupConfig,
    InterpolateConfig,
    OutputFinalConfig,
    RawReferenceConfig,
    StandardizeConfig,
)
from flowanalyzer.preprocess_reference.ops.filter import filter_reference_data
from flowanalyzer.preprocess_reference.ops.group import group_reference_data
from flowanalyzer.preprocess_reference.ops.interpolate import interpolate_reference_data
from flowanalyzer.preprocess_reference.ops.standardize import standardize_reference_data


@asset(required_resource_keys={"reference_storage"}, group_name="Preprocessing_Reference")
def reference_raw(
    context: AssetExecutionContext,
    config: RawReferenceConfig,
) -> dict[str, pd.DataFrame]:
    """
    Load reference data from file (CSV, Excel, etc.) into a dictionary of DataFrames.
    """
    reference_data = load_reference_files(
        reference_storage=context.resources.reference_storage,
        logger=context.log,
        input_params=config,
    )
    context.log.info(
        f"Loaded {len(reference_data)} reference data form "
        f"{Path(*[context.resources.reference_storage.base_path])!s} "
        f"with filter string {config.filter_str}."
    )
    return reference_data


@asset(group_name="Preprocessing_Reference")
def reference_standardized(
    context: AssetExecutionContext,
    reference_raw: dict[str, pd.DataFrame],
    config: StandardizeConfig,
) -> dict[str, pd.DataFrame]:
    """
    Standardize reference data (optional).
    If no operations are provided, return raw data unchanged.
    """
    context.log.info(f"Standardizing reference data with parameters: {config}")
    reference_standardized_data = {
        name: standardize_reference_data(
            reference_data=df, standardize_config=config, logger=context.log
        )
        for name, df in reference_raw.items()
    }
    return reference_standardized_data


@asset(group_name="Preprocessing_Reference")
def reference_filtered(
    context: AssetExecutionContext,
    reference_standardized: dict[str, pd.DataFrame],
    config: FilterConfig,
) -> dict[str, pd.DataFrame]:
    """
    Filter standardized reference data (optional).
    If no operations are provided, return standardized data unchanged.
    """
    context.log.info(f"Filtering reference data with parameters: {config}")
    reference_filtered_data = {
        name: filter_reference_data(reference_data=df, filter_config=config, logger=context.log)
        for name, df in reference_standardized.items()
    }
    return reference_filtered_data


@asset(group_name="Preprocessing_Reference")
def reference_interpolated(
    context: AssetExecutionContext,
    reference_filtered: dict[str, pd.DataFrame],
    config: InterpolateConfig,
) -> dict[str, pd.DataFrame]:
    """
    Interpolate reference data (optional).
    If no operations are provided, return normalized data unchanged.
    """
    context.log.info(f"Interpolating reference data with parameters: {config}")
    reference_interpolated_data = {
        name: interpolate_reference_data(context.log, df, config)
        for name, df in reference_filtered.items()
    }
    return reference_interpolated_data


@asset(group_name="Preprocessing_Reference")
def reference_grouped(
    context: AssetExecutionContext,
    reference_interpolated: dict[str, pd.DataFrame],
    config: GroupConfig,
) -> dict[str, pd.DataFrame]:
    """
    Split interpolated reference dataframe into multiple dictionary of DataFrames.
    If no operations are provided, return interpolated data unchanged.
    """
    context.log.info(f"Grouping interpolated data with parameters: {config}")
    all_groups = {
        group_name: grouped_ref_data
        for data_name, ref_data in reference_interpolated.items()
        for group_name, grouped_ref_data in group_reference_data(
            reference_data=ref_data, grouping_config=config, prefix=data_name, logger=context.log
        ).items()
    }
    return all_groups


@asset(required_resource_keys={"reference_output_storage"}, group_name="Preprocessing_Reference")
def reference_output(
    context: AssetExecutionContext,
    reference_grouped: dict[str, pd.DataFrame],
    config: OutputFinalConfig,
) -> None:
    """
    Save grouped reference data to storage.
    """
    context.log.info(f"Saving grouped reference data to storage with parameters: {config}")
    save_reference_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=reference_grouped,
        output_params=config,
        logger=context.log,
        job_name=context.job_name,
    )
    context.log.info("Reference data saved successfully.")
