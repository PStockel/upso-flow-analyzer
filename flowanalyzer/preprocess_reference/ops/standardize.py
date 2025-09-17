"""This module provides functions to standardize reference data in a pandas DataFrame."""

import logging
import re

import pandas as pd

from flowanalyzer.preprocess_reference.configs import StandardizeConfig
from flowanalyzer.preprocess_reference.constants import (
    CONVERTERS,
    SCALAR_FACTORS,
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
        reference_group: The data group containing the DataFrame and its unit.
        standardize_config: Configuration parameters for standardization operations.
            - standardize_column_names: Configuration for renaming columns.
            - standardize_timestamp: Configuration for timestamp standardization.
            - clean_redundant_columns: Whether to remove redundant columns.
            - clean_redundant_rows: Whether to remove redundant rows.
            - convert_units: Configuration for unit conversion.
            - replace_characters: Configuration for character replacement in specified columns.
        logger: Logger for logging information during the standardization process.

    """
    reference_data = reference_group.data.copy()
    unit = reference_group.unit

    if standardize_config.standardize_column_names:
        logger.info("Applying standardize_column_names")
        reference_data = standardize_column_names(
            reference_data=reference_data,
            unit=unit,
            index_mappings=standardize_config.standardize_column_names.index_mappings,
            replacements=standardize_config.standardize_column_names.replacements,
        )
    if standardize_config.standardize_timestamp:
        logger.info("Applying standardize_timestamp")
        reference_data = standardize_timestamp(
            reference_data=reference_data,
            time_column=standardize_config.standardize_timestamp.time_column,
            timezone=standardize_config.standardize_timestamp.timezone,
        )
    if standardize_config.clean_redundant_columns:
        logger.info("Applying clean_redundant_columns")
        reference_data = clean_redundant_columns(reference_data)
    if standardize_config.clean_redundant_rows:
        logger.info("Applying clean_redundant_rows")
        reference_data = clean_redundant_rows(reference_data)
    if standardize_config.convert_units:
        logger.info("Applying convert_units")
        reference_data = convert_units(
            reference_data=reference_data,
            unit=unit,
            unit_map=standardize_config.convert_units.unit_map,
        )
    if standardize_config.replace_characters:
        logger.info("Applying replace_characters")
        reference_data = replace_characters(
            reference_data=reference_data,
            columns=standardize_config.replace_characters.columns,
            characters_to_replace=standardize_config.replace_characters.characters_to_replace,
        )

    return ReferenceDataGroup(data=reference_data, unit=unit)


### Utility functions for standardization operations ###
def standardize_column_names(
    reference_data: pd.DataFrame,
    unit: str,
    index_mappings: dict[int, str] | None = None,
    replacements: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Standardize column names by cleaning and renaming them based on specified rules.

    Priority order:
        1. Explicit index mappings
        2. Time column name standardization
        3. Data column (oil/gas/water volume/rate) name standardization
        4. Default replacements

    Args:
        reference_data: The DataFrame with non-standard column names.
        unit: The detected unit of the *data* column (e.g., 'bbl', 'bbl/day', 'mcf').
        params: Configuration parameters.
            - replacements: Dict of character replacements.
            - index_mappings: Dict[int, str] mapping column index → explicit new column name.
    """
    ref_df = reference_data.copy()

    if unit:
        if "/" in unit:
            # Rate
            standard_data_col = STANDARD_RATE_COLUMN
        else:
            # Volume
            standard_data_col = STANDARD_VOLUME_COLUMN

    index_mappings = index_mappings or {}
    if standard_data_col:
        index_mappings[1] = standard_data_col

    ref_df.columns = [
        _standardize_column_name(idx, col, index_mappings, replacements)
        for idx, col in enumerate(ref_df.columns)
    ]
    return ref_df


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


def standardize_timestamp(
    reference_data: pd.DataFrame, time_column: str, timezone: str
) -> pd.DataFrame:
    """Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        reference_data: The DataFrame with "time" columns.
        params: Configuration parameters for standardizing timestamps.
    """
    ref_df = reference_data.copy()
    if not pd.api.types.is_datetime64_any_dtype(ref_df[time_column]):
        ref_df[time_column] = pd.to_datetime(ref_df[time_column])

    if ref_df[time_column].dt.tz:
        ref_df[time_column] = ref_df[time_column].dt.tz_convert(timezone)
    else:
        ref_df[time_column] = (
            ref_df[time_column].dt.tz_localize(timezone, ambiguous="NaT").dt.tz_convert(timezone)
        )

    ref_df["unix_timestamp"] = ref_df[time_column].astype("int64") // 10**9

    return ref_df


def clean_redundant_columns(reference_data: pd.DataFrame) -> pd.DataFrame:
    """
    If several columns have the same name, keep the first and drop the rest.
    """
    ref_df = reference_data.loc[:, ~reference_data.columns.duplicated()]
    return ref_df


def clean_redundant_rows(reference_data: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows based on specified criteria.
    Currently, it merges the rows with the same Unix timestamp.
    """
    ref_df = reference_data.loc[~reference_data.duplicated()]
    ref_df = _dedup_by_unix_time(ref_df)
    # NOTE: Further deduplication logic can be added here if needed
    # ref_df = post_dedup_cleanup(ref_df)
    return ref_df


def _dedup_by_unix_time(ref_df: pd.DataFrame, time_col: str = "unix_timestamp") -> pd.DataFrame:
    """
    Given two rows A and B where unix_timestamp(A) == unix_timestamp(B):
        1. If row B has the same missing values as A → remove A (keep later row).
        2. If row B has fewer missing values, and all non-NaN values matching
           (except for 'time') → remove A.
    """
    # TODO: this does not work if the time_col is not in the DataFrame, which is the case
    # at this point in the pipeline.
    ref_df = ref_df.copy()
    ref_df.sort_values(by=[time_col, "time"], inplace=True)  # sort to keep later row
    grouped = ref_df.groupby(time_col)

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
                    compare_cols = [col for col in ref_df.columns if col not in [time_col, "Time"]]
                    if all(pd.isna(row_a[col]) or row_a[col] == row_b[col] for col in compare_cols):
                        redundant = True
                        break

            if not redundant:
                keep_indices.append(group_reset.loc[i, "index"])

        rows_to_keep.extend(keep_indices)

    return ref_df.loc[rows_to_keep].sort_index().reset_index(drop=True)


def convert_units(
    reference_data: pd.DataFrame, unit: str, unit_map: dict[str, dict[str, str]]
) -> pd.DataFrame:
    """
    Convert the unit of the specified columns based on the provided mapping.

    Args:
        reference_data: DataFrame to convert units for.
        unit: The detected unit of the *data* column (e.g., 'bbl', 'bbl/day', 'mcf').
        params: Config with optional unit_map:
            - unit_map: dict[str, dict[str, str]]
              Example: {"pressure": {"psi": "kPa"}, "temperature": {"F": "C"}}
    """
    ref_df = reference_data.copy()

    # Build a working map
    unit_map = unit_map or {}

    # If `unit` is provided, add the standard target for the data column
    if unit:
        target_col, mapping = _standard_target_from_unit(unit)
        # merge: if the target_col already exists, extend its mapping
        unit_map[target_col] = {**unit_map.get(target_col, {}), **mapping}

    if not unit_map:
        return ref_df

    # Apply conversions
    for col, conversions in unit_map.items():
        if col not in ref_df.columns:
            continue
        for old_unit, new_unit in conversions.items():
            ref_df[col] = _convert_series(ref_df[col], old_unit, new_unit)

    return ref_df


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


def _convert_series(series: pd.Series, old_unit: str, new_unit: str) -> pd.Series:
    """Apply a conversion to a numeric series, using scalar or custom converters."""
    ou, nu = old_unit.lower(), new_unit.lower()

    if ou == nu:
        return series

    key = (ou, nu)
    if key in CONVERTERS:
        return CONVERTERS[key](series)

    factor = SCALAR_FACTORS.get(key)
    if factor is not None:
        return series.astype(float) * factor

    # Handle simple rate conversions like 'bbl/day' -> 'm3/day' by splitting volume part
    if "/" in ou and "/" in nu:
        vol_old, per_old = ou.split("/", 1)
        vol_new, per_new = nu.split("/", 1)
        if per_old == per_new:
            # same period; convert only the volume part if we have a factor
            f = SCALAR_FACTORS.get((vol_old, vol_new))
            if f is not None:
                return series.astype(float) * f

    logging.warning(f"Conversion from {old_unit} to {new_unit} not implemented")
    return series


def replace_characters(
    reference_data: pd.DataFrame, columns: list[str], characters_to_replace: dict[str, str]
) -> pd.DataFrame:
    """
    Replace specified characters in given columns of a DataFrame.
    Args:
        reference_data: DataFrame to perform character replacements on.
        param: Configuration parameters.
            - columns: List of column names to apply replacements to.
            - characters_to_replace: Dict of character replacements,
    """
    for col in columns:
        for old, new in characters_to_replace.items():
            reference_data[col] = reference_data[col].astype(str).str.replace(old, new)
    return reference_data
