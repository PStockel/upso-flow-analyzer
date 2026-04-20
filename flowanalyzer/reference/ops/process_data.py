"""Preprocessing operations for gaslift data pipeline.

This module contains op-based implementations for preprocessing gaslift reference data.
The pipeline loads raw gaslift data, aligns it by time, and saves the processed output.
"""

from pathlib import Path

import polars as pl

from dagster import OpExecutionContext, Out, op
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.file import DataFile
from flowanalyzer.data.flow.process_data import load_raw_process_data_files
from flowanalyzer.reference.configs import (
    AlignTimeConfig,
    LoadRawProcessDataConfig,
)
from flowanalyzer.reference.core.aligntime import align_time_dataframe, rename_time_columns
from flowanalyzer.reference.core.field import FieldMapping


@op(
    required_resource_keys={"reference_storage", "set_configuration"},
    out={"process_data": Out(), "process_data_files": Out()},
)
def load_raw_process_data_op(
    context: OpExecutionContext,
    field_mapping: FieldMapping,
    config: LoadRawProcessDataConfig,
) -> tuple[pl.DataFrame, list[DataFile]]:
    """Load raw field process data from CSV/Excel files.

    Collects files matching the filter string and loads them into
    ReferenceDataGroup objects with specified column indices.

    Args:
        context: Dagster execution context with reference_storage resource
        field_mapping: FieldMapping object containing field mapping data
        config: Configuration specifying file filter, extension, headers,
                time column index, and gaslift column indices

    Returns:
        DataFrame containing raw field process data and list of DataFile objects
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dataframe")
        return pl.DataFrame(), []

    process_data_raw, process_data_files = load_raw_process_data_files(
        data_storage=context.resources.reference_storage,
        mapping=field_mapping,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(process_data_raw.columns)} columns process data with {len(process_data_raw)} "
        f"rows from {Path(*[context.resources.reference_storage.base_path])!s} "
        f"with filter string '{config.filter_string}'"
    )

    return process_data_raw, process_data_files


@op(required_resource_keys={"set_configuration"})
def align_time_process_data_op(
    context: OpExecutionContext,
    process_data_raw: pl.DataFrame,
    field_mapping: FieldMapping,
    config: AlignTimeConfig,
) -> pl.DataFrame:
    """Align raw gaslift data by time windowing and unix timestamp calculation.

    Applies time window filtering and computes unix timestamps for the raw process data based
        on the provided configuration.

    Args:
        context: Dagster execution context
        process_data_raw: DataFrame containing raw field process data
        field_mapping: FieldMapping object containing field mapping data
        config: Time alignment configuration with time window and timezone

    Returns:
        DataFrame containing time-aligned process data
    """

    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dataframe")
        return pl.DataFrame()

    # Apply time alignment to each group
    df = align_time_dataframe(
        dataframe=process_data_raw,
        align_time_config=config,
        time_columns=[field_mapping.timestamps_column],
        logger=context.log,
    )

    df = rename_time_columns(dataframe=df, timestamp_column=field_mapping.timestamps_column)

    return df


@op(required_resource_keys={"reference_output_storage", "set_configuration"})
def log_processed_files_op(
    context: OpExecutionContext,
    process_data_files: list[DataFile],
    saved_reference_data: bool,
    saved_gaslift_data: bool,
) -> None:
    """Log the list of process data files that were loaded.

    Args:
        process_data_files: List of DataFile objects representing the loaded process data files.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: Skipping logging of processed files")
        return

    if not process_data_files:
        print("No process data files were loaded.")
        return

    if saved_gaslift_data and saved_reference_data:
        # Update processed files tracking
        update_processed_timestamps(
            files=process_data_files,
            run_id="",
            output_storage=context.resources.reference_output_storage,
            job_name=context.job_def.name,
            logger=context.log,
        )
