"""
This module provides functions to calculate flow rates and
interpolate reference data in a pandas DataFrame.
"""

import logging

import numpy as np
import pandas as pd

from flowanalyzer.reference.configs import CalculateFlowConfig
from flowanalyzer.reference.core.constants import (
    STANDARD_FLOWRATE_UNIT,
    STANDARD_VOLUME_UNITS,
    TIME_CONVERTERS,
)
from flowanalyzer.reference.core.schema import UNIX_TIME_COLUMN
from flowanalyzer.reference.core.standardize import _convert_volume_unit


def calculate_flow(
    reference_data: dict[str, pd.DataFrame],
    config: CalculateFlowConfig,
    logger: logging.Logger | None = None,
) -> dict[str, pd.DataFrame]:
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
        volume_column = f"volume_{STANDARD_VOLUME_UNITS[phase]}"
        if volume_column in phase_data.columns:
            reference_data[phase] = calculate_flow_rate(
                reference_data=phase_data.copy(),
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
    reference_data: pd.DataFrame,
    volume_column: str,
    volume_unit: str,
    time_column: str,
    min_interval_seconds: int = 0,
    max_interval_seconds: int = 1,  # 24 hours in seconds
    logger: logging.Logger | None = None,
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
        volume_unit: The unit of the volume data.
        time_column: The name of the column containing unix-second timestamp data.

    Returns:
        A DataFrame with an additional 'flowrate' column and an additional 'start_unix_timestamp'
            column representing the start of each interval.
    """

    ref_df = reference_data.copy()
    flowrate_unit = STANDARD_FLOWRATE_UNIT
    output_volume_unit, time_unit = flowrate_unit.split("/")

    if volume_column not in ref_df.columns or time_column not in ref_df.columns:
        raise ValueError("DataFrame must contain volume and timestamp columns")

    # Add start_unix_timestamp column as time shifted by 1
    ref_df[f"start_{UNIX_TIME_COLUMN}"] = ref_df[time_column].shift(1).fillna(0).astype(int)

    # Ensure numeric types (coerce bad/missing values to NaN, then drop them)
    # Sort by time to get correct consecutive differences
    ref_df[time_column] = pd.to_numeric(ref_df[time_column], errors="coerce")
    ref_df[volume_column] = pd.to_numeric(ref_df[volume_column], errors="coerce")
    ref_df = ref_df.dropna(subset=[time_column, volume_column])
    ref_df = ref_df.sort_values(time_column)

    ref_df["unix_timestamp_diff"] = ref_df[time_column].diff()
    ref_df["volume_diff"] = ref_df[volume_column].diff()

    if output_volume_unit != volume_unit:
        ref_df["volume_diff"] = _convert_volume_unit(
            series=ref_df["volume_diff"],
            old_unit=volume_unit,
            new_unit=output_volume_unit,
        )
    flowrate_column = f"flowrate_{output_volume_unit}/{time_unit}"

    mask = (ref_df["unix_timestamp_diff"] >= min_interval_seconds) & (
        ref_df["unix_timestamp_diff"] <= max_interval_seconds
    )
    ref_df = ref_df.loc[mask].copy()

    ref_df[flowrate_column] = ref_df["volume_diff"] / TIME_CONVERTERS[("s", time_unit)](
        ref_df["unix_timestamp_diff"]
    )

    # Remove rows with NaN or infinite flowrate values
    valid_flowrate_mask = ref_df[flowrate_column].notna() & np.isfinite(ref_df[flowrate_column])
    ref_df = ref_df[valid_flowrate_mask]

    ref_df = ref_df.drop(columns=["volume_diff", "unix_timestamp_diff"], errors="ignore")

    return ref_df.reset_index(drop=True)
