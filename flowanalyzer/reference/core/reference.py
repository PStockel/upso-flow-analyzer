"""Module containing core functions for processing reference data, including extraction,
separation, and standardization."""

import logging

import pandas as pd

from flowanalyzer.reference.configs import StandardizationConfig
from flowanalyzer.reference.core.field import FieldMapping, SeparatorMapping
from flowanalyzer.reference.core.schema import PHASE_LIST, TIME_COLUMN, UNIX_TIME_COLUMN
from flowanalyzer.reference.core.standardize import (
    clean_redundant_rows,
    convert_reference_data_units,
    standardize_separator_column_names,
)


def extract_reference_data(
    process_data: pd.DataFrame,
    field_mapping: FieldMapping,
    logger: logging.Logger | None = None,
) -> dict[str, pd.DataFrame]:
    """Extract reference data by selecting relevant columns based on field mapping.

    Args:
        process_data: DataFrame containing the raw process data.
        field_mapping: FieldMapping object containing the mapping of reference field names
            to column names in the process_data DataFrame.

    Returns:
        Dictionary mapping separator names to DataFrames containing only the columns relevant for
        reference data.
    """
    reference_data_per_separator = {}
    for separator_name, separator in field_mapping.separators.items():
        columns_to_extract = separator.columns
        columns_to_extract.extend([TIME_COLUMN, UNIX_TIME_COLUMN])
        available_columns = [col for col in columns_to_extract if col in process_data.columns]

        reference_data_per_separator[separator_name] = process_data[available_columns].copy()

    return reference_data_per_separator


def separate_phases(
    reference_data: dict[str, pd.DataFrame],
    field_mapping: FieldMapping,
    logger: logging.Logger | None = None,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Separate reference data into different phases based on field mapping configuration.

    Args:
        reference_data: Dictionary mapping separator names to DataFrames containing reference data.
        field_mapping: FieldMapping object containing the mapping of reference field names
            to column names in the process_data DataFrame.
        logger: Logger for logging information during the separation process.

    Returns:
        Dictionary mapping separator names to DataFrames with separate columns for each phase.
    """
    reference_data_separated = {}
    for separator_name, ref_df in reference_data.items():
        separator_mapping = field_mapping.separators[separator_name]
        ref_df_separated = ref_df.copy()
        ref_df_phases = {}

        for phase in PHASE_LIST:
            columns = [
                TIME_COLUMN,
                UNIX_TIME_COLUMN,
                separator_mapping.production_columns.get(phase),
            ]
            if phase == "gas":
                columns.append(separator_mapping.gas_pressure_column)
                columns.append(separator_mapping.gas_temperature_column)
            available_columns = [col for col in columns if col in ref_df_separated.columns]
            ref_df_per_phase = ref_df_separated[available_columns].copy()
            ref_df_per_phase.dropna(inplace=True)
            ref_df_phases[phase] = ref_df_per_phase

        reference_data_separated[separator_name] = ref_df_phases
    return reference_data_separated


def standardize_reference_data(
    reference_data: dict[str, pd.DataFrame],
    separator_mapping: SeparatorMapping,
    logger: logging.Logger,
    config: StandardizationConfig,
) -> dict[str, pd.DataFrame]:
    """
    Standardize the reference DataFrame, such as renaming data columns, converting units,
    and cleaning data, according to the specified configuration parameters.

    Args:
        reference_data: Dictionary mapping phase names to DataFrames containing reference data for
        each phase.
        separator_mapping: Mapping of separators for standardization.
        logger: Logger for logging information during the standardization process.
        config: Configuration object containing standardization parameters.
    Returns:
        Dictionary mapping phase names to standardized DataFrames for each phase.


    """

    for phase, phase_data in reference_data.items():
        logger.info(
            f"Standardizing reference data for phase '{phase}' with {len(phase_data)} rows."
        )

        reference_data[phase] = clean_redundant_rows(
            dataframe=phase_data,
            data_columns=[separator_mapping.production_columns.get(phase)],
            config=config,
            logger=logger,
        )

        reference_data[phase] = convert_reference_data_units(
            reference_data=reference_data[phase],
            phase=phase,
            separator_mapping=separator_mapping,
            standardize_gas=config.apply_gas_standardization,
            logger=logger,
        )

        reference_data[phase] = standardize_separator_column_names(
            reference_data=reference_data[phase],
            phase=phase,
            separator_mapping=separator_mapping,
            logger=logger,
        )

    return reference_data
