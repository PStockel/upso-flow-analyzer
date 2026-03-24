"""This module provides functions to standardize reference data in a pandas DataFrame."""

import logging

import pandas as pd

from flowanalyzer.reference.configs import StandardizationConfig
from flowanalyzer.reference.core.constants import (
    MSCF_STANDARDIZATION_PRESS_UNIT,
    MSCF_STANDARDIZATION_TEMP_UNIT,
    PRESSURE_CONVERTERS,
    STANDARD_FLOWRATE_UNIT,
    STANDARD_GAS_PRESSURE,
    STANDARD_GAS_TEMP,
    STANDARD_PRESSURE_UNIT,
    STANDARD_VOLUME_UNITS,
    TEMPERATURE_CONVERTERS,
    TIME_CONVERTERS,
    TIME_UNITS,
    VOLUME_CONVERTERS,
    VOLUME_UNITS,
)
from flowanalyzer.reference.core.field import SeparatorMapping, WellMapping
from flowanalyzer.reference.core.schema import PHASE_LIST, TIME_COLUMN, UNIX_TIME_COLUMN


def convert_gaslift_units(
    gaslift_data: pd.DataFrame,
    well_mapping: WellMapping,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Convert the unit of the specified columns based on the provided mapping.

    Args:
        gaslift_data: DataFrame to convert units for.
        well_mapping: Mapping describing the columns and units for the well data.
        logger: Logger for logging information.

    Returns:
        DataFrame with units converted according to the provided mapping.
    """
    df = gaslift_data.copy()

    for press_col in well_mapping.pressure_columns.values():
        if press_col in df.columns:
            df[press_col] = _convert_pressure_unit(
                series=df[press_col],
                old_unit=well_mapping.units.get(f"{press_col}_unit", ""),
                new_unit=STANDARD_PRESSURE_UNIT,
                logger=logger,
            )

    if well_mapping.injection_rate_column in df.columns:
        df[well_mapping.injection_rate_column] = _convert_rate_unit(
            series=df[well_mapping.injection_rate_column],
            old_unit=well_mapping.units.get("injection_rate_unit", ""),
            new_unit=STANDARD_FLOWRATE_UNIT,
            logger=logger,
        )

    return df


def convert_reference_data_units(
    reference_data: pd.DataFrame,
    phase: str,
    separator_mapping: SeparatorMapping,
    standardize_gas: bool = False,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """
    Convert the unit of the specified columns based on the provided mapping.

    Args:
        reference_data: DataFrame to convert units for.
        separator_mapping: Mapping describing the columns and units for the separator data.
        standardize_gas: Flag indicating whether to apply gas standardization.
        logger: Logger for logging information.

    Returns:
        DataFrame with units converted according to the provided mapping.
    """
    ref_df = reference_data.copy()

    if standardize_gas and phase == "gas":
        ref_df = _standardize_gas_volume(
            df=ref_df,
            gas_column=separator_mapping.production_columns.get(phase),
            press_column=separator_mapping.gas_pressure_column,
            press_unit=separator_mapping.units.get("gas_press_unit", ""),
            temp_column=separator_mapping.gas_temperature_column,
            temp_unit=separator_mapping.units.get("gas_temp_unit", ""),
            logger=logger,
        )

    standard_unit = STANDARD_VOLUME_UNITS.get(phase)
    unit = separator_mapping.units.get(f"{phase}_unit", "")
    if not unit:
        if logger:
            logger.warning(
                f"No unit specified for {phase} in separator mapping. "
                f"Skipping unit conversion for {phase}."
            )
        return ref_df
    if unit.lower() == standard_unit.lower():
        return ref_df
    col = separator_mapping.production_columns[phase]
    if col in ref_df.columns:
        ref_df[col] = _convert_volume_unit(
            series=ref_df[col], old_unit=unit, new_unit=standard_unit, logger=logger
        )
    logger.info(f"Converted {col} from {unit} to {standard_unit} for phase {phase}.")

    return ref_df


def standardize_well_column_names(
    gaslift_data: pd.DataFrame,
    well_mapping: WellMapping,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Standardize column names in the gaslift DataFrame based on the provided well mapping.
    This includes renaming columns to a consistent
    format (e.g., "oil_volume", "water_volume", "gas_volume").

    Args:
        gaslift_data: The DataFrame with non-standard column names.
        phase: The phase for which to standardize column names (e.g., "oil", "water", "gas").
        well_mapping: Mapping of wells for standardization.
        logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with standardized column names.
    """
    df = gaslift_data.copy()

    for key, col in well_mapping.pressure_columns.items():
        if col and col in df.columns:
            standard_col = f"{key}_pressure_{STANDARD_PRESSURE_UNIT}"
            df.rename(columns={col: standard_col}, inplace=True)
            logger.info(f"Renamed column '{col}' to '{standard_col}' for pressure.")
        else:
            logger.warning(
                f"No column specified for {key} pressure in well mapping, or column "
                f"'{col}' not found in gaslift data. Skipping renaming for {key} pressure."
            )

    col = well_mapping.injection_rate_column
    if col and col in df.columns:
        standard_col = f"injection_rate_{STANDARD_FLOWRATE_UNIT}"
        df.rename(columns={col: standard_col}, inplace=True)
        logger.info(f"Renamed column '{col}' to '{standard_col}' for injection rate.")
    else:
        logger.warning(
            f"No column specified for injection rate in well mapping, "
            f"or column '{col}' not found in gaslift data. Skipping renaming for injection rate."
        )

    col = well_mapping.injection_volume_column
    if col and col in df.columns:
        standard_col = f"injection_volume_{STANDARD_FLOWRATE_UNIT}"
        df.rename(columns={col: standard_col}, inplace=True)
        logger.info(f"Renamed column '{col}' to '{standard_col}' for injection volume.")
    else:
        logger.warning(
            f"No column specified for injection volume in well mapping, "
            f"or column '{col}' not found in gaslift data. Skipping renaming for injection volume."
        )
    return df


def standardize_separator_column_names(
    reference_data: pd.DataFrame,
    phase: str,
    separator_mapping: SeparatorMapping,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Standardize column names in the reference DataFrame based on the provided separator mapping.
    This includes renaming columns to a consistent
    format (e.g., "oil_volume", "water_volume", "gas_volume").

    Args:
        reference_data: The DataFrame with non-standard column names.
        phase: The phase for which to standardize column names (e.g., "oil", "water", "gas").
        separator_mapping: Mapping of separators for standardization.
        logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with standardized column names.
    """
    ref_df = reference_data.copy()

    col = separator_mapping.production_columns.get(phase)
    if col and col in ref_df.columns:
        standard_col = f"volume_{STANDARD_VOLUME_UNITS[phase]}"
        ref_df.rename(columns={col: standard_col}, inplace=True)
        logger.info(f"Renamed column '{col}' to '{standard_col}' for phase '{phase}'.")
    else:
        logger.warning(
            f"No column specified for {phase} production in separator mapping, "
            f"or column '{col}' not found in reference data. Skipping renaming for {phase}."
        )

    if phase == "gas":
        ref_df.drop(
            columns=[
                separator_mapping.gas_pressure_column,
                separator_mapping.gas_temperature_column,
            ],
            errors="ignore",
            inplace=True,
        )
    return ref_df


def convert_welltest_data_units(
    reference_data: pd.DataFrame,
    welltest_units: dict[str, str],
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Convert the units of the production columns in the well test data according to the provided
    configuration.

    Args:
    reference_data: The DataFrame containing the well test data with production columns.
    welltest_units: Dictionary with well test units for oil, water, and gas.
    logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with converted units for the production columns.
    """

    production_columns = [name for name in reference_data.columns if "production" in name]
    unit_mapping = {
        "oil": (welltest_units.get("oil"), STANDARD_VOLUME_UNITS["oil"]),
        "water": (welltest_units.get("water"), STANDARD_VOLUME_UNITS["water"]),
        "gas": (welltest_units.get("gas"), STANDARD_VOLUME_UNITS["gas"]),
    }

    for col_name in production_columns:
        if col_name not in reference_data.columns:
            continue
        phase = col_name.split("_")[0]

        mapping = unit_mapping.get(phase)
        reference_data[(col_name + mapping[1])] = _convert_volume_unit(
            series=reference_data[col_name], old_unit=mapping[0], new_unit=mapping[1], logger=logger
        )
        reference_data.rename(columns={col_name: f"{col_name}_{mapping[1]}"}, inplace=True)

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


def clean_redundant_rows(
    dataframe: pd.DataFrame,
    data_columns: list[str],
    config: StandardizationConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Remove duplicate rows based on specified criteria.
    Currently, it merges the rows with the same Unix timestamp.

    Args:
        dataframe: DataFrame that may contain duplicate rows.
        data_columns: List of columns to consider for detecting redundant rows.
        config: Configuration for standardization operations.
        logger: Logger for logging information during the standardization process.
    Returns:
        DataFrame with duplicate rows removed.
    """
    df = dataframe.loc[~dataframe.duplicated()]
    if config.remove_redundant_volume_rows:
        df = _remove_redundant_volume_rows(
            data_columns=data_columns,
            ref_df=df,
            logger=logger,
        )
    if config.remove_duplicate_timestamp_rows:
        df = _dedup_by_unix_time(df)

    return df


def _standardize_gas_volume(
    df: pd.DataFrame,
    gas_column: str,
    press_column: str,
    press_unit: str,
    temp_column: str,
    temp_unit: str,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Standardize gas volume to standard conditions using the Ideal Gas Law.

    Args:
        df: DataFrame containing the gas volume, pressure, and temperature columns.
        gas_column: Name of the column containing gas volume to be standardized.
        press_column: Name of the column containing gas pressure.
        press_unit: Unit of the gas pressure column.
        temp_column: Name of the column containing gas temperature.
        temp_unit: Unit of the gas temperature column.
        logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with standardized gas volume.
    """

    if press_column in df.columns and temp_column in df.columns:
        gas_press = df[press_column]
        gas_temp = df[temp_column]
        if not press_unit:
            logger.warning(
                "Gas pressure unit not specified in separator mapping. "
                "Assuming pressure is in psig for conversion purposes."
            )
            press_unit = "psig"
        if not temp_unit:
            logger.warning(
                "Gas temperature unit not specified in separator mapping. "
                "Assuming temperature is in degF for conversion purposes."
            )
            temp_unit = "degF"
        gas_press = _convert_pressure_unit(
            series=gas_press,
            old_unit=press_unit,
            new_unit=MSCF_STANDARDIZATION_PRESS_UNIT,
            logger=logger,
        )
        gas_temp = _convert_temperature_unit(
            series=gas_temp,
            old_unit=temp_unit,
            new_unit=MSCF_STANDARDIZATION_TEMP_UNIT,
            logger=logger,
        )
        # Create temporary DataFrame with time index for rolling window
        temp_df = pd.DataFrame(
            {"gas_press": gas_press, "gas_temp": gas_temp, "time": df[TIME_COLUMN]}
        )

        # Apply 24-hour rolling average
        gas_press = temp_df["gas_press"].rolling(window=24 * 3600, min_periods=1).mean()
        gas_temp = temp_df["gas_temp"].rolling(window=24 * 3600, min_periods=1).mean()

        # Restore original index order
        gas_press = gas_press.reindex(temp_df.index).reset_index(drop=True)
        gas_temp = gas_temp.reindex(temp_df.index).reset_index(drop=True)

        df[gas_column] = (
            df[gas_column].astype(float)
            * (gas_press.astype(float) / STANDARD_GAS_PRESSURE)
            * ((STANDARD_GAS_TEMP + 459.67) / (gas_temp.astype(float) + 459.67))
        )
    elif logger:
        logger.info(
            "Gas pressure or temperature column not found in reference data. "
            "Gas volume conversions that require pressure and temperature will not be "
            "applied."
        )
    return df


def _remove_redundant_volume_rows(
    ref_df: pd.DataFrame,
    data_columns: list[str] | None = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """
    Remove rows generated due to higher modbus sampling compared to actual sensor sampling rate.

    Rows are kept if:
    - Any non-time column has changed from the previous row, OR
    - More than max_time_seconds have elapsed since the last kept row (maintains temporal
      resolution)

    Args:
        ref_df: DataFrame that may contain redundant rows with no change in volume values.
        max_time_seconds: Maximum time (in seconds) between kept rows. Even if values are
            stable, a row will be kept after this interval to preserve temporal information.
            Default: 900s (15 min).
        logger: Logger for logging information during the redundant row removal process.

    Returns:
        DataFrame with redundant rows removed.
    """
    ref_df = ref_df.copy()

    if not data_columns:
        if logger:
            logger.warning(
                "No numeric data columns found (only time columns). Skipping redundant row removal."
            )
        return ref_df

    initial_count = len(ref_df)

    available_data_columns = [col for col in data_columns if col in ref_df.columns]

    # Calculate differences for all non-time columns
    diff_df = ref_df[available_data_columns].diff()

    # A row has changes if any non-time column has a non-zero difference
    has_change = (diff_df != 0).any(axis=1)

    # Create mask for rows to keep
    keep_mask = pd.Series([False] * len(ref_df), index=ref_df.index)

    # Always keep the first row
    keep_mask.iloc[0] = True

    # No time-based filtering, just keep rows with changes
    keep_mask = keep_mask | has_change

    # Filter the dataframe to keep only selected rows
    ref_df = ref_df[keep_mask].reset_index(drop=True)

    rows_removed = initial_count - len(ref_df)
    if rows_removed > 0 and logger:
        logger.info(
            f"Removed {rows_removed} redundant rows where all non-time columns "
            f"had zero change."
            f" ({rows_removed / initial_count * 100:.1f}% of rows)."
            f" Remaining rows: {len(ref_df)}."
        )

    return ref_df


def _dedup_by_unix_time(ref_df: pd.DataFrame, time_col: str = UNIX_TIME_COLUMN) -> pd.DataFrame:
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
    ref_df.sort_values(by=[time_col], inplace=True)  # sort to keep later row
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
                    compare_cols = [col for col in ref_df.columns if col != time_col]
                    if all(pd.isna(row_a[col]) or row_a[col] == row_b[col] for col in compare_cols):
                        redundant = True
                        break

            if not redundant:
                keep_indices.append(group_reset.loc[i, "index"])

        rows_to_keep.extend(keep_indices)

    return ref_df.loc[rows_to_keep].sort_index().reset_index(drop=True)


def _convert_pressure_unit(
    series: pd.Series, old_unit: str, new_unit: str, logger: logging.Logger
) -> pd.Series:
    """Convert pressure units using the PRESSURE_CONVERTERS mapping."""
    ou, nu = old_unit.lower(), new_unit.lower()
    if ou == nu:
        return series
    key = (ou, nu)
    if key in PRESSURE_CONVERTERS:
        return PRESSURE_CONVERTERS[key](series)
    else:
        logger.warning(f"Conversion from {old_unit} to {new_unit} not implemented")
        return series


def _convert_temperature_unit(
    series: pd.Series, old_unit: str, new_unit: str, logger: logging.Logger
) -> pd.Series:
    """Convert temperature units using the TEMPERATURE_CONVERTERS mapping."""
    ou, nu = old_unit.lower(), new_unit.lower()
    if ou == nu:
        return series
    key = (ou, nu)
    if key in TEMPERATURE_CONVERTERS:
        return TEMPERATURE_CONVERTERS[key](series)
    else:
        logger.warning(f"Conversion from {old_unit} to {new_unit} not implemented")
        return series


def _convert_volume_unit(
    series: pd.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pd.Series:
    """Apply a conversion to a numeric series for volume units (e.g., 'bbl', 'm3'), using the
    VOLUME_CONVERTERS mapping. For gas volume conversions that require pressure and temperature,

    Args:
        series: The pandas Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').
        logger: Optional logger for logging information during conversion.

    Returns:
        The converted pandas Series.
    Raises:
        ValueError: If the old or new unit is unsupported.
        NotImplementedError: If the conversion involves rate units, if the conversion is not
            implemented, or if required units for gas conversions are missing.

    """

    ou, nu = old_unit.lower(), new_unit.lower()

    if ou == nu:
        return series
    if "/" in ou or "/" in nu:
        raise NotImplementedError(
            "This function does not support conversion from or to rate units."
        )
    if ou == "" or nu == "":
        raise NotImplementedError(
            f"Unit conversion requires both old and new units to be "
            f"specified. "
            f"Received old_unit='{old_unit}', new_unit='{new_unit}'."
        )
    if ou not in VOLUME_UNITS:
        raise ValueError(f"Unsupported old unit: {old_unit}")
    if nu not in VOLUME_UNITS:
        raise ValueError(f"Unsupported new unit: {new_unit}")

    key = (ou, nu)
    if key in VOLUME_CONVERTERS:
        return VOLUME_CONVERTERS[key](series)
    else:
        raise NotImplementedError(
            f"Unit conversion from {old_unit} to {new_unit} is not implemented."
        )


def _convert_rate_unit(
    series: pd.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pd.Series:
    """Apply a conversion to a numeric series for rate units (e.g., 'bbl/day'),
    using the '_convert_volume_unit' and 'TIME_CONVERTERS'.

    Args:
        series: The pandas Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').
        logger: Optional logger for logging information during conversion.

    Returns:
        The converted pandas Series.
    Raises:
        ValueError: If the old or new unit is unsupported.
        NotImplementedError: If the conversion involves rate units, if the conversion is not
            implemented, or if required units for gas conversions are missing.

    """

    ou, nu = old_unit.lower(), new_unit.lower()
    if "/" in ou and "/" in nu:
        if ou == nu:
            return series
        ou_vol, ou_time = ou.split("/")
        nu_vol, nu_time = nu.split("/")

        series_converted = _convert_volume_unit(series, ou_vol, nu_vol, logger)

        if ou_time == nu_time:
            return series_converted
        else:
            if ou_time not in TIME_UNITS:
                raise ValueError(f"Unsupported old time unit: {ou_time}")
            if nu_time not in TIME_UNITS:
                raise ValueError(f"Unsupported new time unit: {nu_time}")

            key = (ou_time, nu_time)
            if key not in TIME_CONVERTERS:
                raise NotImplementedError(
                    f"Time unit conversion from {ou_time} to {nu_time} is not implemented."
                )
            series_converted = TIME_CONVERTERS[(ou_time, nu_time)](series_converted)
            return series_converted
    else:
        raise ValueError(
            f"Unit conversion requires both old and new units to be rate units "
            f"(e.g., 'bbl/d'). "
            f"Received old_unit='{old_unit}', new_unit='{new_unit}'."
        )
