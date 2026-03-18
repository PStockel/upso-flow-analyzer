"""
This module provides functions to calculate flow rates and
interpolate reference data in a pandas DataFrame.
"""

import logging

import numpy as np
import pandas as pd

from flowanalyzer.preprocess_reference.configs import CalculateFlowConfig
from flowanalyzer.preprocess_reference.core.constants import (
    OUTPUT_COLUMN_ORDER,
    VALID_INTERVAL_SECONDS,
    VOLUME_UNITS,
)
from flowanalyzer.preprocess_reference.core.dataclasses import ReferenceDataGroup


def calculate_flow(
    reference_group: ReferenceDataGroup,
    calculate_flow_config: CalculateFlowConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Enrich the reference DataFrame by calculating flow rates and interpolating missing time values.
    Args:
        reference_group: The data group containing the DataFrame and its unit.
        calculate_flow_config: Configuration parameters for flow calculation operations.
            - calculate_flow_rate: Configuration for calculating flow rates.
            - interpolate: Configuration for interpolating missing values.
        logger: Logger for logging information during the flow calculation process.
    Returns:
        A DataFrame with calculated flow rates and interpolated values (pending) as specified.
    """
    reference_data = reference_group.data.copy()
    unit = reference_group.unit

    if unit in VOLUME_UNITS:
        logger.info("Calculating flow rate based on volume data")
        reference_data = calculate_flow_rate(
            reference_data=reference_data,
            volume_column=calculate_flow_config.calculate_flow_rate.volume_column,
            time_column=calculate_flow_config.calculate_flow_rate.time_column,
            logger=logger,
        )
    if calculate_flow_config.interpolate:
        logger.info("Applying interpolation")
        reference_data = interpolate(
            reference_data=reference_data,
            frequency=calculate_flow_config.interpolate.frequency,
            method=calculate_flow_config.interpolate.method,
            logger=logger,
        )

    # Reorder columns
    order = [col for col in OUTPUT_COLUMN_ORDER if col in reference_data.columns]
    reference_data = reference_data[order]

    return reference_data


### Utility functions for flow calculation operations ###
def calculate_flow_rate(
    reference_data: pd.DataFrame,
    volume_column: str,
    time_column: str,
    logger: logging.Logger,
) -> pd.DataFrame:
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
        time_column: The name of the column containing unix-second timestamp data.
        logger: Logger for reporting removed rows.

    Returns:
        A DataFrame with an additional 'flowrate' column.

    Raises:
        ValueError: If required columns are missing, no rows fall within the valid
            interval range, or all calculated flowrate values are NaN/infinite.
    """
    ref_df = reference_data.copy()

    if volume_column not in ref_df.columns or time_column not in ref_df.columns:
        raise ValueError("DataFrame must contain specified time columns")

    # Add start_unix_timestamp column as time shifted by 1
    ref_df["start_unix_timestamp"] = ref_df[time_column].shift(1).fillna(0).astype(int)

    # Ensure numeric types (coerce bad/missing values to NaN, then drop them)
    # Sort by time to get correct consecutive differences
    ref_df[time_column] = pd.to_numeric(ref_df[time_column], errors="coerce")
    ref_df[volume_column] = pd.to_numeric(ref_df[volume_column], errors="coerce")
    ref_df = ref_df.dropna(subset=[time_column, volume_column])
    ref_df = ref_df.sort_values(time_column)

    ref_df["unix_timestamp_diff"] = ref_df[time_column].diff()
    ref_df["volume_diff"] = ref_df[volume_column].diff()

    mask = (ref_df["unix_timestamp_diff"] >= VALID_INTERVAL_SECONDS[0]) & (
        ref_df["unix_timestamp_diff"] <= VALID_INTERVAL_SECONDS[1]
    )
    ref_df = ref_df.loc[mask].copy()

    ref_df["flowrate"] = ref_df["volume_diff"] / ref_df["unix_timestamp_diff"] * 3600

    # Remove rows with NaN or infinite flowrate values
    initial_count = len(ref_df)
    if initial_count == 0:
        raise ValueError("No valid flowrate values calculated; check input data and intervals")

    valid_flowrate_mask = ref_df["flowrate"].notna() & np.isfinite(ref_df["flowrate"])
    ref_df = ref_df[valid_flowrate_mask]
    removed_count = initial_count - len(ref_df)
    if removed_count > 0:
        logger.warning(
            f"Removed {removed_count} rows with NaN or infinite flowrate values "
            f"({removed_count / initial_count * 100:.1f}% of calculated flowrates)."
        )

    if len(ref_df) == 0:
        raise ValueError(
            "All flowrate values are NaN or infinite after calculation; "
            "check input volume and time data for anomalies"
        )

    ref_df = ref_df.drop(columns=["volume_diff", "unix_timestamp_diff"], errors="ignore")

    return ref_df.reset_index(drop=True)


def interpolate(
    reference_data: pd.DataFrame,
    frequency: str,
    method: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Interpolate the reference DataFrame based on the provided parameters."""
    ref_df = reference_data.copy()

    logger.info("Interpolating is not yet implemented, returning original DataFrame")

    if frequency and method:
        ref_df = interpolate_by_freq(ref_df=ref_df, freq=frequency, method=method)

    return ref_df


def interpolate_by_freq(ref_df: pd.DataFrame, freq: str, method: str) -> pd.DataFrame:
    """Resample the DataFrame by time and interpolate missing values."""
    raise NotImplementedError("interpolate_by_freq is not yet implemented.")
