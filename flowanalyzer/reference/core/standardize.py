"""This module provides functions to standardize reference data in a polars DataFrame."""

import logging

import pandas as pd
import polars as pl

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
from flowanalyzer.reference.core.schema import (
    PHASE_LIST,
    PRODUCTION_COLUMNS,
    PRODUCTION_RATE_COLUMNS,
    TIME_COLUMN,
    UNIX_TIME_COLUMN,
    VOLUME_COLUMN,
    WELLTEST_START_TIME_COLUMN,
    WELLTEST_STOP_TIME_COLUMN,
    WELLTEST_UNIX_START_TIME_COLUMN,
    WELLTEST_UNIX_STOP_TIME_COLUMN,
)


def convert_gaslift_units(
    gaslift_data: pl.DataFrame,
    well_mapping: WellMapping,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Convert the unit of the specified columns based on the provided mapping.

    Args:
        gaslift_data: DataFrame to convert units for.
        well_mapping: Mapping describing the columns and units for the well data.
        logger: Logger for logging information.

    Returns:
        DataFrame with units converted according to the provided mapping.
    """
    df = gaslift_data.clone()

    for press_col in well_mapping.pressure_columns.values():
        if press_col in df.columns:
            df = df.with_columns(
                _convert_pressure_unit(
                    series=df[press_col],
                    old_unit=well_mapping.units.get(f"{press_col}_unit", ""),
                    new_unit=STANDARD_PRESSURE_UNIT,
                    logger=logger,
                ).alias(press_col)
            )

    if well_mapping.injection_rate_column in df.columns:
        df = df.with_columns(
            _convert_rate_unit(
                series=df[well_mapping.injection_rate_column],
                old_unit=well_mapping.units.get("injection_rate_unit", ""),
                new_unit=STANDARD_FLOWRATE_UNIT,
                logger=logger,
            ).alias(well_mapping.injection_rate_column)
        )

    return df


def convert_reference_data_units(
    reference_data: pl.DataFrame,
    phase: str,
    separator_mapping: SeparatorMapping,
    standardize_gas: bool = False,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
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
    ref_df = reference_data.clone()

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
        ref_df = ref_df.with_columns(
            _convert_volume_unit(
                series=ref_df[col], old_unit=unit, new_unit=standard_unit, logger=logger
            ).alias(col)
        )
    logger.info(f"Converted {col} from {unit} to {standard_unit} for phase {phase}.")

    return ref_df


def standardize_well_column_names(
    gaslift_data: pl.DataFrame,
    well_mapping: WellMapping,
    logger: logging.Logger,
) -> pl.DataFrame:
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
    df = gaslift_data.clone()

    for key, col in well_mapping.pressure_columns.items():
        if col and col in df.columns:
            standard_col = f"{key.split('_')[0]}_pressure_{STANDARD_PRESSURE_UNIT}"
            df = df.rename({col: standard_col})
            logger.info(f"Renamed column '{col}' to '{standard_col}' for pressure.")
        else:
            logger.warning(
                f"No column specified for {key} pressure in well mapping, or column "
                f"'{col}' not found in gaslift data. Skipping renaming for {key} pressure."
            )

    col = well_mapping.injection_rate_column
    if col and col in df.columns:
        standard_col = f"injection_rate_{STANDARD_FLOWRATE_UNIT}"
        df = df.rename({col: standard_col})
        logger.info(f"Renamed column '{col}' to '{standard_col}' for injection rate.")
    else:
        logger.warning(
            f"No column specified for injection rate in well mapping, "
            f"or column '{col}' not found in gaslift data. Skipping renaming for injection rate."
        )

    col = well_mapping.injection_volume_column
    if col and col in df.columns:
        standard_col = f"injection_volume_{STANDARD_FLOWRATE_UNIT}"
        df = df.rename({col: standard_col})
        logger.info(f"Renamed column '{col}' to '{standard_col}' for injection volume.")
    else:
        logger.warning(
            f"No column specified for injection volume in well mapping, "
            f"or column '{col}' not found in gaslift data. Skipping renaming for injection volume."
        )
    return df


def standardize_separator_column_names(
    reference_data: pl.DataFrame,
    phase: str,
    separator_mapping: SeparatorMapping,
    logger: logging.Logger,
) -> pl.DataFrame:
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
    ref_df = reference_data.clone()

    col = separator_mapping.production_columns.get(phase)
    if col and col in ref_df.columns:
        standard_col = f"{VOLUME_COLUMN}_{STANDARD_VOLUME_UNITS[phase]}"
        ref_df = ref_df.rename({col: standard_col})
        logger.info(f"Renamed column '{col}' to '{standard_col}' for phase '{phase}'.")
    else:
        logger.warning(
            f"No column specified for {phase} production in separator mapping, "
            f"or column '{col}' not found in reference data. Skipping renaming for {phase}."
        )

    if phase == "gas":
        columns_to_drop = [
            separator_mapping.gas_pressure_column,
            separator_mapping.gas_temperature_column,
        ]
        # Drop only columns that exist in the DataFrame
        existing_columns_to_drop = [col for col in columns_to_drop if col in ref_df.columns]
        if existing_columns_to_drop:
            ref_df = ref_df.drop(existing_columns_to_drop)
    return ref_df


def standardize_production_data(
    reference_data: pl.DataFrame,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Checks for flow rate columns in the reference data and converts them back to cummulative
    production columns if necessary. This is done by multiplying the flow rate with the time
    difference between the start and stop time of the well test.
    """

    production_columns = [name for name in reference_data.columns if "production" in name]

    for col in production_columns:
        unit = col.split("_")[-1]
        phase = col.split("_")[0]
        if "/" in unit:
            logger.info(
                f"Detected flow rate column for {phase} with unit '{unit}'. "
                f"Converting to standard flow rate unit '{STANDARD_FLOWRATE_UNIT}'."
            )

            volume_unit = unit.split("/")[0]
            time_unit = unit.split("/")[1]

            time_diff = (
                reference_data[WELLTEST_STOP_TIME_COLUMN]
                - reference_data[WELLTEST_START_TIME_COLUMN]
            ).dt.seconds()

            time_diff_converted = TIME_CONVERTERS.get(("s", time_unit), lambda x: x)(time_diff)

            new_col_name = f"{PRODUCTION_RATE_COLUMNS[phase]}_{volume_unit}"

            reference_data = reference_data.with_columns(
                [(reference_data[col] * time_diff_converted).alias(new_col_name)]
            )
            reference_data = reference_data.drop(col)
    return reference_data


def convert_welltest_production_units(
    reference_data: pl.DataFrame,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Convert the units of the production columns in the well test data according to the provided
    configuration.

    Args:
    reference_data: The DataFrame containing the well test data with production columns.
    logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with converted units for the production columns.
    """

    production_columns = [name for name in reference_data.columns if "production" in name]

    production_units = {
        col_name.split("_")[0]: col_name.split("_")[-1] for col_name in production_columns
    }

    unit_mapping = {
        "oil": (production_units.get("oil"), STANDARD_VOLUME_UNITS["oil"]),
        "water": (production_units.get("water"), STANDARD_VOLUME_UNITS["water"]),
        "gas": (production_units.get("gas"), STANDARD_VOLUME_UNITS["gas"]),
    }

    # Build rename mapping for all relevant columns
    converted_columns = []
    new_columns = {}

    for col_name in production_columns:
        if col_name not in reference_data.columns:
            continue
        phase = col_name.split("_")[0]

        mapping = unit_mapping.get(phase)
        if mapping[0] != mapping[1]:
            old_unit, new_unit = mapping
            converted_series = _convert_volume_unit(
                series=reference_data[col_name], old_unit=old_unit, new_unit=new_unit, logger=logger
            )
            new_col_name = f"{PRODUCTION_COLUMNS[phase]}_{new_unit}"
            new_columns[new_col_name] = converted_series
            converted_columns.append(col_name)

    # Add new converted columns and remove old ones
    reference_data = reference_data.with_columns([s.alias(name) for name, s in new_columns.items()])
    if converted_columns:
        reference_data = reference_data.drop(
            [col for col in production_columns if col in converted_columns]
        )

    return reference_data


def convert_welltest_als_units(
    reference_data: pl.DataFrame,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Convert the units of the ALS (Artificial Lift System) columns in the well test data according
    to the provided configuration.

    Args:
    reference_data: The DataFrame containing the well test data with ALS columns.
    logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with converted units for the ALS columns.
    """

    als_columns = [name for name in reference_data.columns if "press" in name]

    # Build rename mapping for all relevant columns
    converted_columns = []
    new_columns = {}

    for col_name in als_columns:
        if col_name not in reference_data.columns:
            continue
        pressure_type = ("_").join(col_name.split("_")[:-1])
        unit = col_name.split("_")[-1]

        converted_series = _convert_pressure_unit(
            series=reference_data[col_name],
            old_unit=unit,
            new_unit=STANDARD_PRESSURE_UNIT,
            logger=logger,
        )
        new_col_name = f"{pressure_type}_{STANDARD_PRESSURE_UNIT}"
        new_columns[new_col_name] = converted_series
        converted_columns.append(col_name)

    # Add new converted columns and remove old ones
    reference_data = reference_data.with_columns([s.alias(name) for name, s in new_columns.items()])
    if converted_columns:
        reference_data = reference_data.drop(
            [col for col in als_columns if col in converted_columns]
        )

    return reference_data


def calculate_welltest_rates(
    reference_data: pl.DataFrame,
    logger: logging.Logger,
) -> pl.DataFrame:
    """
    Calculate flow rates for the well test data based on the production volumes and time intervals.

    Args:
        reference_data: The DataFrame containing the well test data with production columns.
        logger: Logger for logging information during the standardization process.

    Returns:
        DataFrame with calculated flow rates for each phase.
    """
    for phase in PHASE_LIST:
        volume_column = f"{PRODUCTION_COLUMNS[phase]}_{STANDARD_VOLUME_UNITS[phase]}"
        if volume_column in reference_data.columns:
            time_diff = (
                reference_data[WELLTEST_UNIX_STOP_TIME_COLUMN]
                - reference_data[WELLTEST_UNIX_START_TIME_COLUMN]
            )
            flow_rate_column = f"{PRODUCTION_RATE_COLUMNS[phase]}_{STANDARD_VOLUME_UNITS[phase]}/d"
            reference_data = reference_data.with_columns(
                _convert_rate_unit(
                    series=reference_data[volume_column] / time_diff,
                    old_unit=f"{STANDARD_VOLUME_UNITS[phase]}/s",
                    new_unit=f"{STANDARD_VOLUME_UNITS[phase]}/d",
                    logger=logger,
                ).alias(flow_rate_column)
            )
    return reference_data


def clean_redundant_rows(
    dataframe: pl.DataFrame,
    data_columns: list[str],
    config: StandardizationConfig,
    logger: logging.Logger,
) -> pl.DataFrame:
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
    df = dataframe.filter(~dataframe.is_duplicated())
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
    df: pl.DataFrame,
    gas_column: str,
    press_column: str,
    press_unit: str,
    temp_column: str,
    temp_unit: str,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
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

        # Apply 24-hour rolling average using time-based rolling window
        # Sort by TIME_COLUMN to ensure correct order for rolling operations
        df = df.sort(TIME_COLUMN)
        df = df.with_columns([gas_press.alias("gas_press_temp"), gas_temp.alias("gas_temp_temp")])

        # Use rolling mean over time duration (24 hours = 86400 seconds)
        df = df.with_columns(
            [
                pl.col("gas_press_temp")
                .rolling_mean_by(TIME_COLUMN, window_size="24h")
                .alias("gas_press_avg"),
                pl.col("gas_temp_temp")
                .rolling_mean_by(TIME_COLUMN, window_size="24h")
                .alias("gas_temp_avg"),
            ]
        )

        # Update gas_column with standardized volume
        df = df.with_columns(
            (
                df[gas_column].cast(pl.Float64)
                * (df["gas_press_avg"].cast(pl.Float64) / STANDARD_GAS_PRESSURE)
                * ((STANDARD_GAS_TEMP + 459.67) / (df["gas_temp_avg"].cast(pl.Float64) + 459.67))
            ).alias(gas_column)
        )

        # Clean up temporary columns
        df = df.drop(["gas_press_temp", "gas_temp_temp", "gas_press_avg", "gas_temp_avg"])

    elif logger:
        logger.info(
            "Gas pressure or temperature column not found in reference data. "
            "Gas volume conversions that require pressure and temperature will not be "
            "applied."
        )
    return df


def _remove_redundant_volume_rows(
    ref_df: pl.DataFrame,
    data_columns: list[str] | None = None,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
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

    if not data_columns:
        if logger:
            logger.warning(
                "No numeric data columns found (only time columns). Skipping redundant row removal."
            )
        return ref_df

    initial_count = len(ref_df)

    available_data_columns = [col for col in data_columns if col in ref_df.columns]
    if not available_data_columns:
        if logger:
            logger.warning(
                "None of the specified data columns for change detection are present in "
                "the DataFrame. Skipping redundant row removal."
            )
        return ref_df

    # Calculate differences for all non-time columns
    diff_exprs = []
    for col in available_data_columns:
        col_dtype = ref_df[col].dtype

        # For numeric columns, use diff().abs() > 0
        if col_dtype.is_numeric():
            diff_exprs.append((pl.col(col).diff().abs() > 0).alias(f"{col}_changed"))
        # For string and other types, check if value differs from previous row
        else:
            diff_exprs.append((pl.col(col) != pl.col(col).shift(1)).alias(f"{col}_changed"))

    # Add diff columns to identify changes
    ref_df_with_diff = ref_df.with_columns(diff_exprs)

    # A row has changes if any non-time column has a non-zero difference
    change_cols = [f"{col}_changed" for col in available_data_columns]
    has_change = pl.any_horizontal(change_cols)

    # Add change detection column
    ref_df_with_diff = ref_df_with_diff.with_columns(has_change.alias("has_change"))

    # Always keep the first row, plus any rows with changes
    ref_df_with_diff = ref_df_with_diff.with_row_index("row_idx")
    ref_df_filtered = ref_df_with_diff.filter((pl.col("row_idx") == 0) | pl.col("has_change"))

    # Drop temporary columns
    temp_cols = [*change_cols, "has_change", "row_idx"]
    ref_df_filtered = ref_df_filtered.drop([c for c in temp_cols if c in ref_df_filtered.columns])

    rows_removed = initial_count - len(ref_df_filtered)
    if rows_removed > 0 and logger:
        logger.info(
            f"Removed {rows_removed} redundant rows where all non-time columns "
            f"had zero change."
            f" ({rows_removed / initial_count * 100:.1f}% of rows)."
            f" Remaining rows: {len(ref_df_filtered)}."
        )

    return ref_df_filtered


def _dedup_by_unix_time(ref_df: pl.DataFrame, time_col: str = UNIX_TIME_COLUMN) -> pl.DataFrame:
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
    # Sort by time_col to keep later rows in case of duplicates
    ref_df = ref_df.sort(time_col)

    # For groups with single timestamp, keep them
    # For groups with multiple timestamps, apply deduplication logic
    ref_df = ref_df.with_row_index("_original_index")

    # Group by time column
    grouped = ref_df.group_by(time_col, maintain_order=True)

    # For each group, determine which rows to keep
    rows_to_keep_indices = []

    for (time_value,), group_df in grouped:
        if len(group_df) == 1:
            rows_to_keep_indices.extend(group_df["_original_index"].to_list())
            continue

        # Complex logic for multiple rows - convert to pandas temporarily for easier manipulation
        group_pd = group_df.to_pandas()
        keep_indices = []

        for i in range(len(group_pd)):
            row_a = group_pd.iloc[i]
            redundant = False

            for j in range(i + 1, len(group_pd)):
                row_b = group_pd.iloc[j]

                # Compare NaN patterns
                nan_mask_a = row_a.isna()
                nan_mask_b = row_b.isna()
                if (nan_mask_a == nan_mask_b).all():
                    redundant = True
                    break

                # If B has fewer NaNs
                if nan_mask_b.sum() < nan_mask_a.sum():
                    compare_cols = [
                        col for col in group_pd.columns if col not in (time_col, "_original_index")
                    ]
                    if all(pd.isna(row_a[col]) or row_a[col] == row_b[col] for col in compare_cols):
                        redundant = True
                        break

            if not redundant:
                keep_indices.append(row_a["_original_index"])

        rows_to_keep_indices.extend(keep_indices)

    # Filter to keep only selected rows and sort back by original order
    ref_df = ref_df.filter(pl.col("_original_index").is_in(rows_to_keep_indices))
    ref_df = ref_df.sort("_original_index").drop("_original_index")

    return ref_df


def _convert_pressure_unit(
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger
) -> pl.Series:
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
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger
) -> pl.Series:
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
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pl.Series:
    """Apply a conversion to a numeric series for volume units (e.g., 'bbl', 'm3'), using the
    VOLUME_CONVERTERS mapping. For gas volume conversions that require pressure and temperature,

    Args:
        series: The polars Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').
        logger: Optional logger for logging information during conversion.

    Returns:
        The converted polars Series.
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
    series: pl.Series, old_unit: str, new_unit: str, logger: logging.Logger | None = None
) -> pl.Series:
    """Apply a conversion to a numeric series for rate units (e.g., 'bbl/day'),
    using the '_convert_volume_unit' and 'TIME_CONVERTERS'.

    Args:
        series: The polars Series to convert.
        old_unit: The current unit of the data (e.g., 'bbl', 'bbl/day').
        new_unit: The desired unit to convert to (e.g., 'm3', 'm3/day').
        logger: Optional logger for logging information during conversion.

    Returns:
        The converted polars Series.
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
            series_converted = TIME_CONVERTERS[(nu_time, ou_time)](series_converted)
            return series_converted
    else:
        raise ValueError(
            f"Unit conversion requires both old and new units to be rate units "
            f"(e.g., 'bbl/d'). "
            f"Received old_unit='{old_unit}', new_unit='{new_unit}'."
        )
