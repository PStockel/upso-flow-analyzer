"""
Assets for the reference data preprocessing pipeline.

This module defines a sequence of Dagster assets for loading, normalizing, filtering, interpolating,
grouping, and saving reference data. Each asset represents a step in the preprocessing pipeline and
is designed to be modular and configurable via resource parameters. The pipeline operates on
dictionaries of pandas DataFrames, supporting flexible multi-table workflows for reference datasets.

Assets:
    - reference_pipeline_flow: Logs the user-provided reference pipeline configuration.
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
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_reference.configs import AlignTimeConfig, CleanedReferenceOutputConfig
from flowanalyzer.preprocess_reference.dataclasses import ReferenceDataGroup
from flowanalyzer.preprocess_reference.ops.aligntime import align_time_reference_data


@asset(
    group_name="Preprocessing_Gaslift",
    required_resource_keys={"reference_storage"},
)
def gaslift_raw(
    context: AssetExecutionContext,
    config: LoadRawGasliftConfig,
) -> dict[str, ReferenceDataGroup]:
    """
    Load gaslift data from raw reference file (CSV, Excel, etc.) into a dictionary of DataFrames.
    """
    gaslift_raw = load_raw_reference_files(
        reference_storage=context.resources.reference_storage,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(gaslift_raw)} gaslift data from "
        f"{Path(*[context.resources.reference_storage.base_path])!s} "
        f"with filter string {config.filter_string}."
    )
    return gaslift_raw


@asset(group_name="Preprocessing_Gaslift")
def gaslift_time_aligned(
    context: AssetExecutionContext,
    gaslift_raw: dict[str, ReferenceDataGroup],
    config: AlignTimeConfig,
) -> dict[str, pd.DataFrame]:
    """
    Align raw gaslift data by time windowing, and calculating unix timestamps.
    """
    context.log.info(f"Aligning raw gaslift data with parameters: {config}")
    gaslift_time_aligned = {
        name: align_time_reference_data(
            reference_group=group, align_time_config=config, logger=context.log
        )
        for name, group in gaslift_raw.items()
    }

    gaslift_data = {
        key: df[[df.columns[-1], *list(df.columns[:-1])]]
        for key, df in ((k, g.data) for k, g in gaslift_time_aligned.items())
    }
    return gaslift_data


@asset(
    required_resource_keys={"reference_output_storage"},
    group_name="Preprocessing_Gaslift",
)
def gaslift_output(
    context: AssetExecutionContext,
    gaslift_time_aligned: dict[str, pd.DataFrame],
    config: CleanedReferenceOutputConfig,
) -> None:
    """
    Save grouped gaslift data to storage.
    """
    context.log.info(f"Saving grouped gaslift data to storage with parameters: {config}")
    save_reference_data(
        data_storage=context.resources.reference_output_storage,
        reference_data_dict=gaslift_time_aligned,
        file_extension=config.file_extension,
        logger=context.log,
        job_name=context.job_name,
    )
    context.log.info("Gaslift data saved successfully.")
