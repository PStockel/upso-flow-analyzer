"""This module provides functions to standardize reference data in a pandas DataFrame."""

import logging
import re

import pandas as pd

from flowanalyzer.reference.configs import StandardizeConfig, WellTestUnitConversionConfig
from flowanalyzer.reference.core.constants import (
    CONVERTERS,
    PHASE_LIST,
    SCALAR_FACTORS,
    STANDARD_RATE_COLUMN,
    STANDARD_VOLUME_COLUMN,
    STANDARD_VOLUME_UNIT,
)
from flowanalyzer.reference.core.dataclasses import ReferenceDataGroup


def standardize_reference_data(
    reference_group: ReferenceDataGroup,
    standardize_config: StandardizeConfig,
    logger: logging.Logger,
) -> ReferenceDataGroup:
    """
    Standardize the reference DataFrame, such as renaming data columns, converting units,
    and cleaning data, according to the specified configuration parameters.

    Args:
        reference_group: The data group containing the DataFrame and its unit.
        standardize_config: Configuration parameters for standardization operations.
            - standardize_column_names: Configuration for renaming columns.
            - clean_redundant_columns: Whether to remove redundant columns.
            - clean_redundant_rows: Whether to remove redundant rows.
            - convert_units: Configuration for unit conversion.
            - replace_characters: Configuration for character replacement in specified columns.
        logger: Logger for logging information during the standardization process.

    Returns:
        A new ReferenceDataGroup with the standardized DataFrame and the same unit.

    """
    reference_data = reference_group.data.copy()

    if standardize_config.standardize_column_names:
        logger.info("Applying standardize_column_names")
        reference_data = standardize_column_names(
            reference_data=reference_data,
            unit=reference_group.unit,
            index_mappings=standardize_config.standardize_column_names.index_mappings,
            replacements=standardize_config.standardize_column_names.replacements,
        )
    if standardize_config.clean_redundant_columns:
        logger.info("Applying clean_redundant_columns")
        reference_data = clean_redundant_columns(reference_data)
    if standardize_config.clean_redundant_rows:
        logger.info("Applying clean_redundant_rows")
        reference_data = clean_redundant_rows(reference_data)
    if reference_group.unit:
        logger.info("Applying convert_units")
        reference_data = convert_units(
            reference_data=reference_data,
            unit=reference_group.unit,
            unit_map=standardize_config.convert_units.unit_map,
            logger=logger,
        )
    if standardize_config.replace_characters:
        logger.info("Applying replace_characters")
        reference_data = replace_characters(
            reference_data=reference_data,
            columns=standardize_config.replace_characters.columns,
            characters_to_replace=standardize_config.replace_characters.characters_to_replace,
        )

    return ReferenceDataGroup(data=reference_data, unit=reference_group.unit)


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
        2. Data column (oil/gas/water volume/rate) name standardization
        3. Default replacements

    Args:
        reference_data: The DataFrame with non-standard column names.
        unit: The detected unit of the *data* column (e.g., 'bbl', 'bbl/day', 'mcf').
        index_mappings: Mapping column index → explicit new column name.
        replacements: Dict of character replacements.

    Returns:
        DataFrame with standardized column names.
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

    Args:
        idx: Column index.
        col: Original column name.
        index_mappings: Mapping column index → explicit new column name.
        replacements: Dict of character replacements.

    Returns:
        Standardized column name.
    """
    if index_mappings and idx in index_mappings:
        return index_mappings[idx]

    cleaned = _clean_raw_column_name(col)

    if cleaned != "time":
        cleaned = _apply_replacements(cleaned, replacements)

    return cleaned


def unit_conversion_welltest_data(
    reference_data: pd.DataFrame,
    welltest_units: dict[str, str],
    standardize_config: WellTestUnitConversionConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Convert the units of the production columns in the well test data according to the provided
    configuration.

    Args:
    reference_data: The DataFrame containing the well test data with production columns.
    welltest_units: Dictionary with well test units for oil, water, and gas.
    standardize_config: Configuration parameters for unit conversion, including input and output
        units for oil, water, and gas.
    logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with converted units for the production columns.
    """

    production_columns = [name for name in reference_data.columns if "production" in name]
    unit_mapping = {
        "oil": (welltest_units.get("oil"), standardize_config.output_oil_unit),
        "water": (welltest_units.get("water"), standardize_config.output_water_unit),
        "gas": (welltest_units.get("gas"), standardize_config.output_gas_unit),
    }

    for col_name in production_columns:
        if col_name not in reference_data.columns:
            continue
        phase = col_name.split("_")[0]

        mapping = unit_mapping.get(phase)
        reference_data[(col_name + mapping[1])] = _convert_series(
            reference_data[col_name], mapping[0], mapping[1]
        )

    return reference_data


def combine_meters_welltest_data(
    reference_data: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Combine multiple production columns for the same phase into a single column.

    Args:
    reference_data: The DataFrame containing the well test data with production columns.
    logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with combined production columns for each phase.
    """

    phases = PHASE_LIST

    reference_data_combined = reference_data.copy()
    for phase in phases:
        phase_columns = [
            col for col in reference_data.columns if phase in col and "production" in col
        ]

        if len(phase_columns) > 1:
            reference_data_combined = reference_data_combined.drop(
                columns=phase_columns, errors="ignore"
            )
            reference_data_combined[f"{phase}_production"] = reference_data[phase_columns].sum(
                axis=1
            )

    return reference_data_combined


def _clean_raw_column_name(col: str) -> str:
    return re.sub(r":?\s*Unnamed: \d+_level_\d+", "", col).strip().lower()


def _apply_replacements(name: str, replacements: dict[str, str]) -> str:
    for old, new in replacements.items():
        name = name.replace(old.lower(), new)
    return name


def clean_redundant_columns(reference_data: pd.DataFrame) -> pd.DataFrame:
    """
    If several columns have the same name, keep the first and drop the rest.

    Args:
        reference_data: DataFrame that may contain duplicate column names.
    Returns:
        DataFrame with duplicate columns removed.
    """
    ref_df = reference_data.loc[:, ~reference_data.columns.duplicated()]
    return ref_df


def clean_redundant_rows(reference_data: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows based on specified criteria.
    Currently, it merges the rows with the same Unix timestamp.

    Args:
        reference_data: DataFrame that may contain duplicate rows.
    Returns:
        DataFrame with duplicate rows removed.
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

    Args:
        ref_df: DataFrame to deduplicate based on Unix timestamp.
        time_col: Name of the column containing Unix timestamps.

    Returns:
        DataFrame with duplicate rows (based on Unix timestamp) removed according to the criteria.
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
                    compare_cols = [col for col in ref_df.columns if col not in {time_col, "Time"}]
                    if all(pd.isna(row_a[col]) or row_a[col] == row_b[col] for col in compare_cols):
                        redundant = True
                        break

            if not redundant:
                keep_indices.append(group_reset.loc[i, "index"])

        rows_to_keep.extend(keep_indices)

    return ref_df.loc[rows_to_keep].sort_index().reset_index(drop=True)


def convert_units(
    reference_data: pd.DataFrame,
    unit: str,
    unit_map: dict[str, dict[str, str]],
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Convert the unit of the specified columns based on the provided mapping.

    Args:
        reference_data: DataFrame to convert units for.
        unit: The detected unit of the *data* column (e.g., 'bbl', 'bbl/day', 'mcf').
        unit_map: Mapping of column names to their unit conversion mappings.
            Example: {"pressure": {"psi": "kPa"}, "temperature": {"F": "C"}}
        logger: Logger for logging information.

    Returns:
        DataFrame with units converted according to the provided mapping.
    """
    ref_df = reference_data.copy()

    target_col, mapping = _standard_target_from_unit(unit)
    unit_map[target_col] = mapping
    logger.info(f"Updated unit_map: {unit_map}")

    if not unit_map:
        return ref_df

    # Apply conversions
    for col, conversions in unit_map.items():
        if col not in ref_df.columns:
            continue
        for old_unit, new_unit in conversions.items():
            ref_df[col] = _convert_series(ref_df[col], old_unit, new_unit)

    return ref_df


def _split_unit(unit: str) -> tuple[str, str | None]:
    """Return (base_unit, time_period) from a unit like 'bbl/day' or 'mcf'.

    Args:
        unit: The unit string to split.

    Returns:
        A tuple of (base_unit, time_period) where time_period is None if not a rate.

    """
    unit = (unit or "").strip().lower()
    if "/" in unit:
        base, period = unit.split("/", 1)
        return base, period
    return unit, None


def _standard_target_from_unit(unit: str) -> tuple[str, dict[str, str]]:
    """
    From a provided unit (e.g., 'bbl/day' or 'mcf'), return:
    - target column name to convert (e.g., 'flowrate' or 'volume')
    - a mapping {old_unit: new_unit} to be merged into unit_map

    Args:
        unit: The detected unit of the *data* column (e.g., 'bbl', 'bbl/day', 'mcf').

    Returns:
        A tuple of (target_column_name, {old_unit: new_unit}) for unit conversion
    """
    _, period = _split_unit(unit)
    if period:  # rate
        return STANDARD_RATE_COLUMN, {unit.lower(): f"{STANDARD_VOLUME_UNIT}/{period}"}
    else:  # volume
        return STANDARD_VOLUME_COLUMN, {unit.lower(): STANDARD_VOLUME_UNIT}


def _convert_series(series: pd.Series, old_unit: str, new_unit: str) -> pd.Series:
    """Apply a conversion to a numeric series, using scalar or custom converters.

    Args:
        series: The pandas Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').

    Returns:
        The converted pandas Series.
    """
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
        columns: List of column names to apply replacements to.
        characters_to_replace: Dict of character replacements, where keys are characters to be
            replaced and values are the replacement characters.

    Returns:
        DataFrame with specified characters replaced in the given columns.
    """
    for col in columns:
        for old, new in characters_to_replace.items():
            reference_data[col] = reference_data[col].astype(str).str.replace(old, new)
    return reference_data
