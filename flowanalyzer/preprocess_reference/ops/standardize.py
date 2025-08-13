"""This module provides functions to standardize reference data in a pandas DataFrame."""

import logging
import re

import pandas as pd

from flowanalyzer.preprocess_reference.configs import (
    ConvertUnitsConfig,
    ReplaceCharactersConfig,
    StandardizeColumnNamesConfig,
    StandardizeConfig,
    StandardizeTimestampConfig,
)


def standardize_reference_data(
    reference_data: pd.DataFrame, standardize_config: StandardizeConfig, logger: logging.Logger
) -> pd.DataFrame:
    """
    Standardize the reference DataFrame, such as renaming columns, converting timestamps and units,
    and cleaning data, according to the specified configuration parameters.

    Args:
        reference_data: The DataFrame containing the reference data to be standardized.
        standardize_config: Configuration parameters for standardization operations.
            - standardize_column_names: Configuration for renaming columns.
            - standardize_timestamp: Configuration for timestamp standardization.
            - clean_redundant_columns: Whether to remove redundant columns.
            - clean_redundant_rows: Whether to remove redundant rows.
            - convert_units: Configuration for unit conversion.
            - replace_characters: Configuration for character replacement in specified columns.
        logger: Logger for logging information during the standardization process.

    """

    standardized_data = reference_data.copy()

    if standardize_config.standardize_column_names:
        logger.info("Applying standardize_column_names")
        standardized_data = standardize_column_names(
            standardized_data, standardize_config.standardize_column_names
        )
    if standardize_config.standardize_timestamp:
        logger.info("Applying standardize_timestamp")
        standardized_data = standardize_timestamp(
            standardized_data, standardize_config.standardize_timestamp
        )
    if standardize_config.clean_redundant_columns:
        logger.info("Applying clean_redundant_columns")
        standardized_data = clean_redundant_columns(standardized_data)
    if standardize_config.clean_redundant_rows:
        logger.info("Applying clean_redundant_rows")
        standardized_data = clean_redundant_rows(standardized_data)
    if standardize_config.convert_units:
        logger.info("Applying convert_units")
        standardized_data = convert_units(standardized_data, standardize_config.convert_units)
    if standardize_config.replace_characters:
        logger.info("Applying replace_characters")
        standardized_data = replace_characters(
            standardized_data, standardize_config.replace_characters
        )

    return standardized_data


### Utility functions for standardization operations ###
def standardize_column_names(
    df: pd.DataFrame, params: StandardizeColumnNamesConfig
) -> pd.DataFrame:
    """
    Standardize column names by cleaning and renaming them based on specified rules.
    Default operations include:
        - Removing some suffixes
        - Lowercasing all names
        - Renaming time related columns to "Time_Raw"

    Args:
        df: The DataFrame with non-standard column names.
        params: Configuration parameters for standardizing column names.
            - replacements: Dictionary of old to new column name mappings.
    """
    df = df.copy()
    for col in df.columns:
        cleaned = re.sub(r":?\s*Unnamed: \d+_level_\d+", "", col).strip().lower()

        if any(keyword in cleaned for keyword in ["t_stamp", "date", "time"]):
            cleaned = "Time_Raw"

        replacement_dict = params.replacements
        if replacement_dict:
            for old, new in replacement_dict.items():
                cleaned = cleaned.replace(old.lower(), new)
        df = df.rename(columns={col: cleaned})
    return df


def standardize_timestamp(df: pd.DataFrame, params: StandardizeTimestampConfig) -> pd.DataFrame:
    """Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        df: The DataFrame with timestamp columns.
        params: Configuration parameters for standardizing timestamps.
    """
    df = df.copy()

    if not pd.api.types.is_datetime64_any_dtype(df[params.time_col]):
        df[params.time_col] = pd.to_datetime(df[params.time_col])

    if df[params.time_col].dt.tz:
        df[params.time_col] = df[params.time_col].dt.tz_convert(params.timezone)
    else:
        df[params.time_col] = (
            df[params.time_col]
            .dt.tz_localize(params.timezone, ambiguous="NaT")
            .dt.tz_convert(params.timezone)
        )

    df["Timestamp unix [s]"] = df[params.time_col].astype("int64") // 10**9

    return df


def clean_redundant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    If several columns have the same name, keep the first and drop the rest.
    """
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def clean_redundant_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows based on specified criteria.
    Currently, it merges the rows with the same Unix timestamp.
    """
    df = df.loc[~df.duplicated()]
    df = dedup_by_unix_time(df)
    # NOTE: Further deduplication logic can be added here if needed
    # df = post_dedup_cleanup(df)
    return df


def dedup_by_unix_time(df: pd.DataFrame, time_col: str = "Timestamp unix [s]") -> pd.DataFrame:
    """
    Given two rows A and B where Timestamp unix [s](A) == Timestamp unix [s](B):
        1. If row B has the same missing values as A → remove A (keep later row).
        2. If row B has fewer missing values, and all non-NaN values matching
           (except for Time_Raw) → remove A.
    """
    # TODO: this does not work if the time_col is not in the DataFrame, which is the case
    # at this point in the pipeline.
    df = df.copy()
    df.sort_values(by=[time_col, "Time_Raw"], inplace=True)  # sort to keep later row
    grouped = df.groupby(time_col)

    rows_to_keep = []

    for _, group in grouped:
        if len(group) == 1:
            rows_to_keep.append(group.index[0])
            continue

        group_reset = group.reset_index()
        keep_indices = []
        for i, row_a in group_reset.iterrows():
            redundant = False
            for j in range(i + 1, len(group_reset)):
                row_b = group_reset.loc[j]

                # Compare NaN patterns
                nan_mask_a = row_a.isna()
                nan_mask_b = row_b.isna()
                if (nan_mask_a == nan_mask_b).all():
                    redundant = True
                    break

                # If B has fewer NaNs
                if nan_mask_b.sum() < nan_mask_a.sum():
                    compare_cols = [col for col in df.columns if col not in [time_col, "Time_Raw"]]
                    if all(pd.isna(row_a[col]) or row_a[col] == row_b[col] for col in compare_cols):
                        redundant = True
                        break

            if not redundant:
                keep_indices.append(group_reset.loc[i, "index"])

        rows_to_keep.extend(keep_indices)

    return df.loc[rows_to_keep].sort_index().reset_index(drop=True)


def convert_units(df: pd.DataFrame, param: ConvertUnitsConfig) -> pd.DataFrame:
    """Convert the unit of the specified columns based on the provided mapping.
    Args:
        df: The DataFrame with columns to convert.
        param: Configuration parameters for unit conversion.
            - unit_map: dict[str, dict[str, str]]
                A mapping of column names to their unit conversion mappings.
                Example: {"pressure": {"psi": "kPa"}, "temperature": {"F": "C"}}
    """
    df = df.copy()

    if not param.unit_map:
        return df

    # Example unit conversion logic (to be customized as needed)
    for col, conversions in param.unit_map.items():
        if col in df.columns:
            for old_unit, new_unit in conversions.items():
                if old_unit == "psi" and new_unit == "kPa":
                    df[col] = df[col].astype(float) * 6.89476  # PSI to KPa
                elif old_unit == "F" and new_unit == "C":
                    df[col] = (df[col].astype(float) - 32) * 5 / 9  # Fahrenheit to Celsius
                # Add more conversions as needed
                else:
                    logging.warning(
                        f"Conversion from {old_unit} to {new_unit} not implemented for column {col}"
                    )

    return df


def replace_characters(df: pd.DataFrame, param: ReplaceCharactersConfig) -> pd.DataFrame:
    """
    Replace specified characters in given columns of a DataFrame.
    eg. replacements = {"-": "_"}

    """
    columns = param.columns
    replacements = param.replacements
    for col in columns:
        for old, new in replacements.items():
            df[col] = df[col].astype(str).str.replace(old, new)
    return df
