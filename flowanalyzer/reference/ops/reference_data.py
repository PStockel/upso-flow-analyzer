"""Ops for reference data preprocessing pipeline.

This module contains thin wrapper ops around business logic functions for preprocessing
reference data. Each op corresponds to a step in the reference preprocessing pipeline:
loading, aligning time, standardizing, filtering, calculating flow, segmenting, and saving.

The ops are designed to be chained together in a Dagster job to create an end-to-end
preprocessing workflow.
"""

import polars as pl

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.reference import save_reference_data
from flowanalyzer.reference.configs import (
    CalculateFlowConfig,
    CleanedReferenceOutputConfig,
    StandardizationConfig,
)
from flowanalyzer.reference.core.calculateflow import calculate_flow
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.reference import (
    extract_reference_data,
    separate_phases,
    standardize_reference_data,
)
from flowanalyzer.reference.core.wellassignment import assign_wells_to_reference
from flowanalyzer.utils.filenames import Dirnames


@op(required_resource_keys={"set_configuration"})
def extract_reference_op(
    context: OpExecutionContext,
    process_data: pl.DataFrame,
    field_mapping: FieldMapping,
) -> dict[str, dict[str, pl.DataFrame]] | None:
    """Preprocess reference data by extracting the relevant columns.

    return reference_standardized_data

    """

    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dataframe")
        return None

    reference_data = extract_reference_data(process_data=process_data, field_mapping=field_mapping)

    reference_data = separate_phases(
        reference_data=reference_data, field_mapping=field_mapping, logger=context.log
    )

    context.log.info(f"Extracted reference data for separators: {list(reference_data.keys())}")

    return reference_data


@op(required_resource_keys={"set_configuration"})
def standardize_reference_op(
    context: OpExecutionContext,
    reference_data: dict[str, dict[str, pl.DataFrame]] | None,
    field_mapping: FieldMapping,
    config: StandardizationConfig,
) -> dict[str, dict[str, pl.DataFrame]] | None:
    """Standardize reference data (column names, units, cleaning).

    Wraps the standardize_reference_data() function to standardize column names,
    convert units, and clean redundant data.

    Args:
        context: Dagster op execution context providing logging.
        reference_data: Dictionary of reference data groups.
        config: Configuration for standardization operations.

    Returns:
        Dictionary of standardized reference data groups.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dataframe")
        return None

    reference_standardized_data = {
        separator_name: standardize_reference_data(
            reference_data=ref,
            separator_mapping=field_mapping.separators[separator_name],
            logger=context.log,
            config=config,
        )
        for separator_name, ref in reference_data.items()
    }
    return reference_standardized_data


@op(required_resource_keys={"set_configuration"})
def calculate_flow_op(
    context: OpExecutionContext,
    reference_data: dict[str, dict[str, pl.DataFrame]] | None,
    config: CalculateFlowConfig,
) -> dict[str, dict[str, pl.DataFrame]] | None:
    """Calculate flow rate from volume data and interpolate missing values.

    Wraps the calculate_flow() function to compute flow rates from cumulative
    volume data and optionally interpolate missing values.

    Args:
        context: Dagster op execution context providing logging.
        reference_data: Dictionary of reference data groups.
        config: Configuration for flow calculation and interpolation.

    Returns:
        Dictionary mapping reference names to DataFrames with calculated flow rates.
    """

    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dataframe")
        return None

    reference_flow_calculated = {
        separator_name: calculate_flow(reference_data=ref, config=config, logger=context.log)
        for separator_name, ref in reference_data.items()
    }
    return reference_flow_calculated


@op(required_resource_keys={"set_configuration"})
def assign_wells_to_reference_op(
    context: OpExecutionContext,
    reference_data: dict[str, dict[str, pl.DataFrame]] | None,
    field_mapping: FieldMapping,
    welltest: pl.DataFrame,
) -> dict[str, dict[str, pl.DataFrame]] | None:
    """Assign wells to reference data based on well test information.

    Wraps the assign_wells_to_reference() function to enrich the reference data with
    well assignments based on the provided well test data and field mapping.

    Args:
        context: Dagster op execution context providing logging.
        reference_data: Dictionary of reference data groups.
        field_mapping: FieldMapping object containing the mapping of field names to column names.
        welltest: DataFrame containing the standardized well test data.

    Returns:
        Dictionary of reference data groups enriched with well assignments.
    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: returning empty dataframe")
        return None

    context.log.info("Assigning wells to reference data based on well test information.")
    reference_well_assigned = {
        separator_name: assign_wells_to_reference(
            reference_data=ref,
            field_mapping=field_mapping,
            separator_name=separator_name,
            welltest=welltest,
            logger=context.log,
        )
        for separator_name, ref in reference_data.items()
    }
    return reference_well_assigned


@op(required_resource_keys={"reference_output_storage", "set_configuration"})
def save_reference_output_op(
    context: OpExecutionContext,
    reference_data: dict[str, dict[str, pl.DataFrame]] | None,
    field_mapping: FieldMapping,
    config: CleanedReferenceOutputConfig,
) -> bool:
    """Save processed reference data to storage.

    Wraps the save_reference_data() function to save the final processed
    reference data to the configured output storage location.

    Args:
        context: Dagster op execution context providing resources and logging.
        reference_data: Dictionary of reference data groups to save.
        field_mapping: FieldMapping object containing the mapping of field names to column names.
            Currtently not used in this function but included for future use.
        config: Configuration for output format and storage.

    """
    if context.resources.set_configuration:
        context.log.info("Configuration mode: Skipping saving reference data to storage")
        return False

    context.log.info(f"Saving reference data to storage with parameters: {config}")

    for separator_name, ref_data in reference_data.items():
        phase_row_counts = {
            phase_name: phase_data.height for phase_name, phase_data in ref_data.items()
        }
        total_rows = sum(phase_row_counts.values())
        context.log.info(
            "Saving reference data for separator "
            f"'{separator_name}' with {total_rows} total rows across phases: "
            f"{phase_row_counts}."
        )
        save_reference_data(
            data_storage=context.resources.reference_output_storage,
            reference_data_dict=ref_data,
            file_extension=config.file_extension,
            logger=context.log,
            sub_directory=f"{separator_name}/{Dirnames.cleaned_reference}",
            job_name=Dirnames.separators,
        )
    context.log.info("Reference data saved successfully.")
    return True
