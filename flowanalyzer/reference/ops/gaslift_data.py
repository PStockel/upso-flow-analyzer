"""Ops for gaslift data preprocessing.

This module contains thin wrapper ops around business logic functions for preprocessing
gaslift data. Each op corresponds to a step in the gaslift preprocessing pipeline:
loading, aligning time, standardizing, filtering, calculating flow, segmenting, and saving.

The ops are designed to be chained together in a Dagster job to create an end-to-end
preprocessing workflow.
"""

import polars as pl

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.gaslift import save_gaslift_data
from flowanalyzer.reference.configs import (
    CleanedReferenceOutputConfig,
    StandardizationConfig,
)
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.gaslift import extract_gaslift_data, standardize_gaslift_data
from flowanalyzer.utils.filenames import Dirnames


@op(required_resource_keys={"set_configuration"})
def extract_gaslift_op(
    context: OpExecutionContext,
    process_data: pl.DataFrame,
    field_mapping: FieldMapping,
) -> dict[str, pl.DataFrame] | None:
    """Extract gaslift data from raw process data.

    Args:
        context: Dagster op execution context providing logging.
        process_data: Raw process data as a polars DataFrame.
        field_mapping: Field mapping for the gaslift data.

    Returns:
        Dictionary of extracted gaslift data, keyed by well name. Each value is a polars
            DataFrame containing the extracted gaslift data for that well. Returns None if in
            configuration mode.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dictionary")
        return None

    gaslift_data = extract_gaslift_data(process_data=process_data, field_mapping=field_mapping)

    context.log.info(f"Extracted gaslift data for wells: {list(gaslift_data.keys())}")

    return gaslift_data


@op(required_resource_keys={"set_configuration"})
def standardize_gaslift_op(
    context: OpExecutionContext,
    gaslift_data: dict[str, pl.DataFrame] | None,
    field_mapping: FieldMapping,
    config: StandardizationConfig,
) -> dict[str, pl.DataFrame] | None:
    """Standardize gaslift data (column names, units, cleaning).

    Wraps the standardize_gaslift_data() function to standardize column names,
    convert units, and clean redundant data.

    Args:
        context: Dagster op execution context providing logging.
        gaslift_data: Dictionary of gaslift data groups to standardize.
        field_mapping: Field mapping for the gaslift data.
        config: Configuration for standardization operations.

    Returns:
        Dictionary of standardized gaslift data.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dictionary")
        return None

    gaslift_standardized_data = {
        well_name: standardize_gaslift_data(
            gaslift_data=ref,
            well_mapping=field_mapping.wells[well_name],
            logger=context.log,
            config=config,
        )
        for well_name, ref in gaslift_data.items()
    }
    return gaslift_standardized_data


@op(required_resource_keys={"reference_output_storage", "set_configuration"})
def save_gaslift_output_op(
    context: OpExecutionContext,
    gaslift_data: dict[str, pl.DataFrame] | None,
    field_mapping: FieldMapping,
    config: CleanedReferenceOutputConfig,
) -> bool:
    """Save processed gaslift data to storage.

    Wraps the save_reference_data() function to save the final processed
    gaslift data to the configured output storage location.

    Args:
        context: Dagster op execution context providing resources and logging.
        gaslift_data: Dictionary of gaslift data groups to save.
        config: Configuration for output format and storage.
    Returns:
        bool: True if saving was successful, False if skipped due to configuration mode.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: skipping saving gaslift data to storage")
        return False

    context.log.info(f"Saving gaslift data to storage with parameters: {config}")

    for well_name, data in gaslift_data.items():
        context.log.info(f"Saving gaslift data for well '{well_name}' with {len(data)} rows.")
        save_gaslift_data(
            data_storage=context.resources.reference_output_storage,
            gaslift_data=data,
            file_extension=config.file_extension,
            logger=context.log,
            sub_directory=f"{well_name}/{Dirnames.cleaned_gaslift}",
            job_name=Dirnames.wells,
        )
    context.log.info("Gaslift data saved successfully.")
    return True
