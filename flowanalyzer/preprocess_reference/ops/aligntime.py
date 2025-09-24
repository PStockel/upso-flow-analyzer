"""
This module provides functions to align time in reference data.
"""

import logging

import pandas as pd

from flowanalyzer.preprocess_reference.configs import AlignTimeConfig
from flowanalyzer.preprocess_reference.constants import CUSTOM_TIMESTAMP_COLUMN
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup


def align_time_reference_data(
    reference_group: ReferenceDataGroup,
    align_time_config: AlignTimeConfig,
    logger: logging.Logger,
) -> ReferenceDataGroup:
    """
    Prepare regularized time column for the reference group.
    This includes selecting data within a time window, and computing Unix timestamps.
    Args:
        reference_group: The data group containing the DataFrame and its unit.
        align_time_config: Configuration parameters for time alignment operations.
            - time_window: Configuration for selecting data within a time window.
            - compute_unix_timestamp: Configuration for adding Unix timestamp columns.
        logger: Logger for logging information during the time alignment process.
    Returns:
        A ReferenceDataGroup with the aligned time data.
    """
    reference_data = reference_group.data.copy()

    if align_time_config.time_window:
        logger.info("Selecting data within time window")
        reference_data = get_time_windowed_data(
            reference_data=reference_data,
            time_column=align_time_config.time_window.time_column,
            start_time=align_time_config.time_window.start_time,
            end_time=align_time_config.time_window.end_time,
        )
    if align_time_config.compute_unix_timestamp:
        logger.info("Computing Unix timestamps")
        reference_data = compute_unix_timestamp(
            reference_data=reference_data,
            time_column=align_time_config.compute_unix_timestamp.time_column,
            timezone=align_time_config.compute_unix_timestamp.timezone,
        )

    return ReferenceDataGroup(data=reference_data, unit=reference_group.unit)


### Utility functions for time alignment ###
def get_time_windowed_data(
    reference_data: pd.DataFrame,
    time_column: str,
    start_time: str,
    end_time: str,
) -> pd.DataFrame:
    """
    Select reference data by a time window.
    Args:
        reference_data: The DataFrame to filter.
        time_column: The name of the column containing time data.
        start_time: The start time of the window (inclusive).
        end_time: The end time of the window (inclusive).
    Returns:
        A DataFrame filtered by the specified time window.
    """
    # Identify time column and rename it to 'time' for consistency
    reference_data.columns = [
        "time" if _is_time_column(col) else col for col in reference_data.columns
    ]

    reference_data[time_column] = pd.to_datetime(reference_data[time_column])
    if start_time:
        start_ts = pd.to_datetime(start_time).value
        reference_data = reference_data[reference_data[time_column].astype("int64") >= start_ts]
    if end_time:
        end_ts = pd.to_datetime(end_time).value
        reference_data = reference_data[reference_data[time_column].astype("int64") <= end_ts]

    return reference_data


def _is_time_column(name: str) -> bool:
    return any(keyword in name.lower() for keyword in CUSTOM_TIMESTAMP_COLUMN)


def compute_unix_timestamp(
    reference_data: pd.DataFrame, time_column: str, timezone: str
) -> pd.DataFrame:
    """
    Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        reference_data: The DataFrame with timestamp columns.
        time_column: The name of the column containing time data.
        timezone: The timezone to which the timestamps should be converted.
    Returns:
        A DataFrame with an additional 'unix_timestamp' column.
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
