"""
This module provides functions to calculate flow rates and
interpolate reference data in a polars DataFrame.
"""

import logging

import polars as pl

from flowanalyzer.constants import SECONDS_IN_DAY
from flowanalyzer.reference.configs import CalculateFlowConfig
from flowanalyzer.reference.core.constants import (
    STANDARD_FLOWRATE_UNIT,
    STANDARD_VOLUME_UNITS,
    TIME_CONVERTERS,
)
from flowanalyzer.reference.core.schema import FLOWRATE_COLUMN, UNIX_TIME_COLUMN, VOLUME_COLUMN
from flowanalyzer.reference.core.unit import convert_volume_unit


def calculate_flow(
    reference_data: dict[str, pl.DataFrame],
    config: CalculateFlowConfig,
    logger: logging.Logger | None = None,
) -> dict[str, pl.DataFrame]:
    """
    Enrich the reference DataFrame by calculating flow rates and interpolating missing time values.
    Args:
        reference_data: A dictionary containing DataFrames for each phase and their units.
        config: Configuration for flow calculation, including parameters for valid time intervals.
        logger: Logger for logging information during the flow calculation process.
    Returns:
        A dictionary with DataFrames containing calculated flow rates and interpolated values
            (pending) as specified.
    """

    for phase, phase_data in reference_data.items():
        volume_unit = STANDARD_VOLUME_UNITS.get(phase)
        volume_column = f"{VOLUME_COLUMN}_{STANDARD_VOLUME_UNITS[phase]}"
        if volume_column in phase_data.columns:
            reference_data[phase] = calculate_flow_rate(
                reference_data=phase_data,
                volume_column=volume_column,
                volume_unit=volume_unit,
                time_column=UNIX_TIME_COLUMN,
                min_interval_seconds=config.min_interval_seconds,
                max_interval_seconds=config.max_interval_seconds,
                logger=logger,
            )
            if logger:
                logger.info(
                    f"Calculated flow rate for {phase} phase using volume column "
                    f"'{volume_column}' and time column '{UNIX_TIME_COLUMN}'."
                )
        elif logger:
            logger.warning(
                f"Volume column for phase '{phase}' not found in reference data. "
                f"Expected column name: '{volume_column}'. "
                f"Skipping flow rate calculation for this phase."
            )

    return reference_data


### Utility functions for flow calculation operations ###
def calculate_flow_rate(
    reference_data: pl.DataFrame,
    volume_column: str,
    volume_unit: str,
    time_column: str,
    min_interval_seconds: int = 0,
    max_interval_seconds: int = SECONDS_IN_DAY,  # 24 hours in seconds
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
    """
    Compute per-interval flowrate from cumulative volume and unix-second timestamps.

    Steps:
      1) Copy the time[n-1] as a new column start_time[n]
      2) unix_timestamp_diff = time[n] - time[n-1]
      3) volume_diff = volume[n] - volume[n-1]
      4) keep only rows with 600s <= unix_timestamp_diff <= 1200s
      5) flowrate = volume_diff / unix_timestamp_diff * 3600 (convert to hourly rate)

    Args:
        reference_data: The DataFrame with volume and time columns.
        volume_column: The name of the column containing cumulative volume data.
        volume_unit: The unit of the volume data.
        time_column: The name of the column containing unix-second timestamp data.
        min_interval_seconds: Minimum allowed time difference between consecutive data points to
            be included in flow rate calculation.
        max_interval_seconds: Maximum allowed time difference between consecutive data points to
            be included in flow rate calculation.
        logger: Logger for logging information during the flow rate calculation process.

    Returns:
        A DataFrame with an additional 'flowrate' column and an additional 'start_unix_timestamp'
            column representing the start of each interval.
    """

    ref_df = reference_data
    flowrate_unit = STANDARD_FLOWRATE_UNIT
    output_volume_unit, time_unit = flowrate_unit.split("/")

    if volume_column not in ref_df.columns or time_column not in ref_df.columns:
        raise ValueError("DataFrame must contain volume and timestamp columns")

    # Add start_unix_timestamp column as time shifted by 1

    # Ensure numeric types (cast with strict=False to coerce bad values to null)
    # Sort by time to get correct consecutive differences
    ref_df = ref_df.with_columns(
        [
            pl.col(time_column).cast(pl.Float64, strict=False),
            pl.col(volume_column).cast(pl.Float64, strict=False),
        ]
    )
    ref_df = ref_df.drop_nulls(subset=[time_column, volume_column])
    ref_df = ref_df.sort(time_column)

    ref_df = ref_df.with_columns(
        pl.col(time_column).shift(1).fill_null(0).cast(pl.Int64).alias(f"start_{UNIX_TIME_COLUMN}")
    )

    ref_df = ref_df.with_columns(
        [
            pl.col(time_column).diff().alias("unix_timestamp_diff"),
            pl.col(volume_column).diff().alias("volume_diff"),
        ]
    )

    if output_volume_unit != volume_unit:
        converted_volume = convert_volume_unit(
            series=ref_df["volume_diff"],
            old_unit=volume_unit,
            new_unit=output_volume_unit,
        )
        ref_df = ref_df.with_columns(pl.Series("volume_diff", converted_volume))

    flowrate_column = f"{FLOWRATE_COLUMN}_{output_volume_unit}/{time_unit}"

    mask = (pl.col("unix_timestamp_diff") >= min_interval_seconds) & (
        pl.col("unix_timestamp_diff") <= max_interval_seconds
    )
    ref_df = ref_df.filter(mask)

    # Calculate flowrate
    converted_timestamps = TIME_CONVERTERS[("s", time_unit)](ref_df["unix_timestamp_diff"])
    ref_df = ref_df.with_columns(
        (pl.col("volume_diff") / converted_timestamps).alias(flowrate_column)
    )

    # Remove rows with null or infinite flowrate values
    ref_df = ref_df.filter(
        pl.col(flowrate_column).is_not_null() & pl.col(flowrate_column).is_finite()
    )

    ref_df = ref_df.drop(["volume_diff", "unix_timestamp_diff"])

    return ref_df
