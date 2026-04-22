"""Module containing core functions for processing gaslift data."""

import logging

import polars as pl

from flowanalyzer.reference.configs import StandardizationConfig
from flowanalyzer.reference.core.field import FieldMapping, WellMapping
from flowanalyzer.reference.core.schema import TIME_COLUMNS
from flowanalyzer.reference.core.standardize import (
    clean_redundant_rows,
    convert_gaslift_units,
    standardize_well_column_names,
)


def extract_gaslift_data(
    process_data: pl.DataFrame,
    field_mapping: FieldMapping,
    logger: logging.Logger | None = None,
) -> dict[str, pl.DataFrame]:
    """Extract gaslift data by selecting relevant columns based on field mapping.

    Args:
        process_data: DataFrame containing the raw process data.
        field_mapping: FieldMapping object containing the mapping of gaslift field names
            to column names in the process_data DataFrame.
        logger: Logger for logging information during the data extraction process.

    Returns:
        Dictionary mapping well names to DataFrames containing only the columns relevant for
        gaslift data.
    """
    gaslift_data_per_well = {}
    for well_name, well in field_mapping.wells.items():
        columns_to_extract = [*well.columns, *TIME_COLUMNS]

        available_columns = [col for col in columns_to_extract if col in process_data.columns]

        gaslift_data_per_well[well_name] = process_data.select(available_columns)

    return gaslift_data_per_well


def standardize_gaslift_data(
    gaslift_data: pl.DataFrame,
    well_mapping: WellMapping,
    logger: logging.Logger,
    config: StandardizationConfig,
) -> pl.DataFrame:
    """
    Standardize the gaslift DataFrame, such as renaming data columns, converting units,
    and cleaning data, according to the specified configuration parameters.

    Args:
        gaslift_data: DataFrame containing gaslift data.
        well_mapping: Mapping of wells for standardization.
        logger: Logger for logging information during the standardization process.
        config: Configuration parameters for standardization, including parameters for cleaning
            redundant rows.

    Returns:
        Dictionary mapping phase names to standardized DataFrames for each phase.


    """

    if gaslift_data.is_empty():
        logger.warning("Gaslift data is empty. Skipping standardization.")
        return gaslift_data

    logger.info(f"Standardizing gaslift data with {len(gaslift_data)} rows.")
    gaslift_data = convert_gaslift_units(
        gaslift_data=gaslift_data,
        well_mapping=well_mapping,
        logger=logger,
    )

    gaslift_data = standardize_well_column_names(
        gaslift_data=gaslift_data,
        well_mapping=well_mapping,
        logger=logger,
    )

    gaslift_data = clean_redundant_rows(
        dataframe=gaslift_data, data_columns=well_mapping.columns, config=config, logger=logger
    )

    return gaslift_data
