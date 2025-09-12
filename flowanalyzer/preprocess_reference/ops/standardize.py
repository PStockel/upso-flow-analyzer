"""This module provides functions to standardize reference data in a pandas DataFrame."""

import logging
import re
from typing import Callable

import pandas as pd

from flowanalyzer.preprocess_reference.configs import (
    ConvertUnitsConfig,
    ReplaceCharactersConfig,
    StandardizeColumnNamesConfig,
    StandardizeConfig,
    StandardizeTimestampConfig,
)
from flowanalyzer.preprocess_reference.constants import (
    STANDARD_RATE_COLUMN,
    STANDARD_VOLUME_COLUMN,
    STANDARD_VOLUME_UNIT,
)
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup


def standardize_reference_data(
    reference_group: ReferenceDataGroup,
    standardize_config: StandardizeConfig,
    logger: logging.Logger,
) -> ReferenceDataGroup:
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
    reference_data = reference_group.data
    unit = reference_group.unit
    standardized_data = reference_data.copy()

    if standardize_config.standardize_column_names:
        logger.info("Applying standardize_column_names")
        standardized_data = standardize_column_names(
            standardized_data, unit, standardize_config.standardize_column_names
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
        standardized_data = convert_units(standardized_data, unit, standardize_config.convert_units)
    if standardize_config.replace_characters:
        logger.info("Applying replace_characters")
        standardized_data = replace_characters(
            standardized_data, standardize_config.replace_characters
        )

    return ReferenceDataGroup(data=standardized_data, unit=unit)


### Utility functions for standardization operations ###
def standardize_column_names(
    df: pd.DataFrame, unit: str, params: StandardizeColumnNamesConfig
) -> pd.DataFrame:
    """
    Standardize column names by cleaning and renaming them based on specified rules.

    Priority order:
        1. Explicit index mappings
        2. Time column name standardization
        3. Data column (oil/gas/water volume/rate) name standardization
        4. Default replacements

    Args:
        df: The DataFrame with non-standard column names.
        params: Configuration parameters.
            - replacements: Dict of character replacements.
            - index_mappings: Dict[int, str] mapping column index → explicit new column name.
    """
    df = df.copy()

    if unit:
        if "/" in unit:
            # Rate
            standard_data_col = STANDARD_RATE_COLUMN
        else:
            # Volume
            standard_data_col = STANDARD_VOLUME_COLUMN

    index_mappings = params.index_mappings or {}
    if standard_data_col:
        index_mappings[1] = standard_data_col

    df.columns = [
        _standardize_column_name(idx, col, index_mappings, params.replacements)
        for idx, col in enumerate(df.columns)
    ]
    return df


def _standardize_column_name(
    idx: int, col: str, index_mappings: dict[int, str], replacements: dict[str, str]
) -> str:
    """
    Standardize a single column name using the configured rules.
    """
    if index_mappings and idx in index_mappings:
        return index_mappings[idx]

    cleaned = _clean_raw_column_name(col)

    if _is_time_column(cleaned):
        return "time"

    if cleaned != "time":
        cleaned = _apply_replacements(cleaned, replacements)

    return cleaned


def _clean_raw_column_name(col: str) -> str:
    return re.sub(r":?\s*Unnamed: \d+_level_\d+", "", col).strip().lower()


def _is_time_column(name: str) -> bool:
    return any(keyword in name for keyword in ["t_stamp", "date", "time", "datetime"])


def _apply_replacements(name: str, replacements: dict[str, str]) -> str:
    for old, new in replacements.items():
        name = name.replace(old.lower(), new)
    return name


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

    df["unix_timestamp"] = df[params.time_col].astype("int64") // 10**9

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
    df = _dedup_by_unix_time(df)
    # NOTE: Further deduplication logic can be added here if needed
    # df = post_dedup_cleanup(df)
    return df


def _dedup_by_unix_time(df: pd.DataFrame, time_col: str = "Timestamp unix [s]") -> pd.DataFrame:
    """
    Given two rows A and B where Timestamp unix [s](A) == Timestamp unix [s](B):
        1. If row B has the same missing values as A → remove A (keep later row).
        2. If row B has fewer missing values, and all non-NaN values matching
           (except for 'Time') → remove A.
    """
    # TODO: this does not work if the time_col is not in the DataFrame, which is the case
    # at this point in the pipeline.
    df = df.copy()
    df.sort_values(by=[time_col, "Time"], inplace=True)  # sort to keep later row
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
                    compare_cols = [col for col in df.columns if col not in [time_col, "Time"]]
                    if all(pd.isna(row_a[col]) or row_a[col] == row_b[col] for col in compare_cols):
                        redundant = True
                        break

            if not redundant:
                keep_indices.append(group_reset.loc[i, "index"])

        rows_to_keep.extend(keep_indices)

    return df.loc[rows_to_keep].sort_index().reset_index(drop=True)


def convert_units(df: pd.DataFrame, unit: str, params: ConvertUnitsConfig) -> pd.DataFrame:
    """
    Convert the unit of the specified columns based on the provided mapping.

    Args:
        df: DataFrame to convert (copied inside).
        unit: The detected unit of the *data* column (e.g., 'bbl', 'bbl/day', 'mcf').
        params: Config with optional unit_map:
            - unit_map: dict[str, dict[str, str]]
              Example: {"pressure": {"psi": "kPa"}, "temperature": {"F": "C"}}
    """
    df = df.copy()

    # Build a working map
    unit_map: dict[str, dict[str, str]] = dict(params.unit_map or {})

    # If `unit` is provided, add the standard target for the data column
    if unit:
        target_col, mapping = _standard_target_from_unit(unit)
        # merge: if the target_col already exists, extend its mapping
        unit_map[target_col] = {**unit_map.get(target_col, {}), **mapping}

    if not unit_map:
        return df

    # Apply conversions
    for col, conversions in unit_map.items():
        if col not in df.columns:
            continue
        for old_unit, new_unit in conversions.items():
            df[col] = _convert_series(df[col], old_unit, new_unit)

    return df


def _split_unit(u: str) -> tuple[str, str | None]:
    """Return (base_unit, time_period) from a unit like 'bbl/day' or 'mcf'."""
    u = (u or "").strip().lower()
    if "/" in u:
        base, period = u.split("/", 1)
        return base, period
    return u, None


def _standard_target_from_unit(unit: str) -> tuple[str, dict[str, str]]:
    """
    From a provided unit (e.g., 'bbl/day' or 'mcf'), return:
    - target column name to convert (e.g., 'flowrate' or 'volume')
    - a mapping {old_unit: new_unit} to be merged into unit_map
    """
    base, period = _split_unit(unit)
    if period:  # rate
        return STANDARD_RATE_COLUMN, {unit.lower(): f"{STANDARD_VOLUME_UNIT}/{period}"}
    else:  # volume
        return STANDARD_VOLUME_COLUMN, {unit.lower(): STANDARD_VOLUME_UNIT}


# Primitive conversion factors (scalars); extend as needed
_SCALAR_FACTORS: dict[tuple[str, str], float] = {
    ("psi", "kpa"): 6.89476,
    ("bbl", "m3"): 0.158987,
}

# Non-linear or custom converters
_CONVERTERS: dict[tuple[str, str], Callable[[pd.Series], pd.Series]] = {
    ("f", "c"): lambda s: (s.astype(float) - 32) * 5.0 / 9.0,
    # Gas volume conversion at standard conditions:
    # (mscf at 60°F, 14.696 psia to cubic meters at 100°F and 114.696 psia)
    # TODO: conversion should depend on actual pressure and temperature
    ("mscf", "m3"): lambda s: s.astype(float)
    * 1000
    * (14.696 / 114.696)
    * ((100 + 459.67) / (60 + 459.67))
    * 0.0283168,
}


def _convert_series(series: pd.Series, old_unit: str, new_unit: str) -> pd.Series:
    """Apply a conversion to a numeric series, using scalar or custom converters."""
    ou, nu = old_unit.lower(), new_unit.lower()
    key = (ou, nu)
    if key in _CONVERTERS:
        return _CONVERTERS[key](series)

    factor = _SCALAR_FACTORS.get(key)
    if factor is not None:
        return series.astype(float) * factor

    # Handle simple rate conversions like 'bbl/day' -> 'm3/day' by splitting volume part
    if "/" in ou and "/" in nu:
        vol_old, per_old = ou.split("/", 1)
        vol_new, per_new = nu.split("/", 1)
        if per_old == per_new:
            # same period; convert only the volume part if we have a factor
            f = _SCALAR_FACTORS.get((vol_old, vol_new))
            if f is not None:
                return series.astype(float) * f

    logging.warning(f"Conversion from {old_unit} to {new_unit} not implemented")
    return series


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
