"""Preprocessing operations for gaslift data pipeline.

This module contains op-based implementations for preprocessing gaslift reference data.
The pipeline loads raw gaslift data, aligns it by time, and saves the processed output.
"""

from pathlib import Path

import pandas as pd

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.gaslift import load_raw_gaslift_files, save_gaslift_data
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_reference.configs import AlignTimeConfig, CleanedReferenceOutputConfig
from flowanalyzer.preprocess_reference.core.aligntime import align_time_reference_data
from flowanalyzer.preprocess_reference.core.constants import UNIX_TIMESTAMP_COLUMN
from flowanalyzer.preprocess_reference.core.dataclasses import ReferenceDataGroup


@op(required_resource_keys={"reference_storage"})
def load_raw_gaslift_op(
    context: OpExecutionContext,
    config: LoadRawGasliftConfig,
) -> dict[str, ReferenceDataGroup]:
    """Load raw gaslift data from CSV/Excel files.

    Collects files matching the filter string and loads them into
    ReferenceDataGroup objects with specified column indices.

    Args:
        context: Dagster execution context with reference_storage resource
        config: Configuration specifying file filter, extension, headers,
                time column index, and gaslift column indices

    Returns:
        Dictionary mapping gaslift group names to ReferenceDataGroup objects
        containing raw time-series data
    """
    gaslift_raw = load_raw_gaslift_files(
        reference_storage=context.resources.reference_storage,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(gaslift_raw)} gaslift groups from "
        f"{Path(*[context.resources.reference_storage.base_path])!s} "
        f"with filter '{config.filter_string}'"
    )

    return gaslift_raw


@op
def align_time_gaslift_op(
    context: OpExecutionContext,
    gaslift_raw: dict[str, ReferenceDataGroup],
    config: AlignTimeConfig,
) -> dict[str, pd.DataFrame]:
    """Align raw gaslift data by time windowing and unix timestamp calculation.

    Applies time window filtering and computes unix timestamps for each
    gaslift group. Reorders columns to place unix_timestamp first.

    Args:
        context: Dagster execution context
        gaslift_raw: Dictionary of raw gaslift data groups
        config: Time alignment configuration with time window and timezone

    Returns:
        Dictionary of time-aligned DataFrames with unix_timestamp as first column

    Raises:
        ValueError: If the expected unix timestamp column is missing after alignment
    """
    context.log.info(f"Aligning {len(gaslift_raw)} gaslift groups with config: {config}")

    # Apply time alignment to each group
    gaslift_time_aligned = {
        name: align_time_reference_data(
            reference_group=group,
            align_time_config=config,
            logger=context.log,
        )
        for name, group in gaslift_raw.items()
    }

    # Reorder columns: unix_timestamp first
    gaslift_data = {}
    for key, group in gaslift_time_aligned.items():
        df = group.data
        if UNIX_TIMESTAMP_COLUMN not in df.columns:
            raise ValueError(
                f"Column '{UNIX_TIMESTAMP_COLUMN}' not found in group '{key}'. "
                f"Available columns: {list(df.columns)}. "
                f"Ensure compute_unix_timestamp is enabled in AlignTimeConfig."
            )
        other_columns = [col for col in df.columns if col != UNIX_TIMESTAMP_COLUMN]
        gaslift_data[key] = df[[UNIX_TIMESTAMP_COLUMN, *other_columns]]

    context.log.info(f"Time alignment complete for {len(gaslift_data)} groups")

    return gaslift_data


@op(required_resource_keys={"reference_output_storage"})
def save_gaslift_output_op(
    context: OpExecutionContext,
    gaslift_time_aligned: dict[str, pd.DataFrame],
    config: CleanedReferenceOutputConfig,
) -> None:
    """Save processed gaslift data to storage.

    Saves each gaslift DataFrame to the cleaned_gaslift directory with
    time range tags in the filename.

    Args:
        context: Dagster execution context with reference_output_storage resource
        gaslift_time_aligned: Dictionary of time-aligned gaslift DataFrames
        config: Output configuration specifying file extension
    """
    context.log.info(
        f"Saving {len(gaslift_time_aligned)} gaslift groups with extension .{config.file_extension}"
    )

    try:
        job_name = context.job_name
    except Exception:
        job_name = ""

    save_gaslift_data(
        data_storage=context.resources.reference_output_storage,
        gaslift_data_dict=gaslift_time_aligned,
        file_extension=config.file_extension,
        logger=context.log,
        job_name=job_name,
    )

    context.log.info("Gaslift data saved successfully to cleaned_gaslift/")
