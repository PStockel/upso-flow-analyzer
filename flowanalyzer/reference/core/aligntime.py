"""
This module provides functions to align time in reference data.
"""

import logging

import pandas as pd

from flowanalyzer.reference.configs import AlignTimeConfig
from flowanalyzer.reference.core.constants import (
    CUSTOM_TIMESTAMP_COLUMN,
    STANDARD_TIMEZONE,
)
from flowanalyzer.reference.core.dataclasses import ReferenceDataGroup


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

    time_column = "time"
    reference_data.columns = [
        time_column if _is_time_column(col) else col for col in reference_data.columns
    ]

    if align_time_config.compute_unix_timestamp:
        logger.info("Computing Unix timestamps")
        reference_data = compute_unix_timestamp(
            reference_data=reference_data,
            source_tz=align_time_config.compute_unix_timestamp.timezone,
        )

    if align_time_config.time_window:
        logger.info("Selecting data within time window")
        reference_data = get_time_windowed_data(
            reference_data=reference_data,
            start_time=align_time_config.time_window.start_time,
            end_time=align_time_config.time_window.stop_time,
        )

    return ReferenceDataGroup(data=reference_data, unit=reference_group.unit)


def align_time_welltest_data(
    reference_data: pd.DataFrame,
    align_time_config: AlignTimeConfig,
    logger: logging.Logger,
) -> pd.DataFrame:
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

    if align_time_config.compute_unix_timestamp:
        logger.info("Computing Unix timestamps")
        reference_data = compute_unix_timestamp(
            reference_data=reference_data,
            source_tz=align_time_config.compute_unix_timestamp.timezone,
            time_columns=["start_time", "end_time"],
        )

    if align_time_config.time_window:
        logger.info("Selecting data within time window")
        reference_data = get_time_windowed_data(
            reference_data=reference_data,
            start_time=align_time_config.time_window.start_time,
            end_time=align_time_config.time_window.stop_time,
            start_time_column="unix_start_time",
            end_time_column="unix_end_time",
        )

    return reference_data


### Utility functions for time alignment ###
def get_time_windowed_data(
    reference_data: pd.DataFrame,
    start_time: str,
    end_time: str,
    start_time_column: str = "unix_timestamp",
    end_time_column: str = "unix_timestamp",
) -> pd.DataFrame:
    """
    Select reference data by a time window.
    Args:
        reference_data: The DataFrame to filter.
        start_time: The start time of the window (inclusive).
        end_time: The end time of the window (inclusive).
        start_time_column: The name of the column containing the start time (in Unix timestamp).
        end_time_column: The name of the column containing the end time (in Unix timestamp).
    Returns:
        A DataFrame filtered by the specified time window.
    """
    # Identify time column and rename it to 'time' for consistency

    if start_time:
        start_ts = pd.to_datetime(start_time).value
        reference_data = reference_data[
            reference_data[start_time_column].astype("int64") >= start_ts
        ]
    if end_time:
        end_ts = pd.to_datetime(end_time).value
        reference_data = reference_data[reference_data[end_time_column].astype("int64") <= end_ts]

    return reference_data


def _is_time_column(name: str) -> bool:
    return any(keyword in name.lower() for keyword in CUSTOM_TIMESTAMP_COLUMN)


def compute_unix_timestamp(
    reference_data: pd.DataFrame, source_tz: str, time_columns: list[str] = ["time"]
) -> pd.DataFrame:
    """
    Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        reference_data: The DataFrame with timestamp columns.
        source_tz: The timezone of the input timestamps.
    Returns:
        A DataFrame with an additional 'unix_timestamp' column converted from the 'time' column.
    """
    ref_df = reference_data.copy()

    for time_column in time_columns:
        if not pd.api.types.is_datetime64_any_dtype(ref_df[time_column]):
            ref_df[time_column] = pd.to_datetime(ref_df[time_column], errors="coerce")

        # Drop completely unparsable rows up front
        ref_df = ref_df.dropna(subset=[time_column])

        if ref_df[time_column].dt.tz is None:
            if source_tz is None:
                raise ValueError("Source timezone must be specified for naive datetime data.")
            ref_df[time_column] = ref_df[time_column].dt.tz_localize(source_tz, ambiguous="NaT")
        ref_df[time_column] = ref_df[time_column].dt.tz_convert(STANDARD_TIMEZONE)

        # Drop any NaT created by DST ambiguity before integer conversion
        ref_df = ref_df.dropna(subset=[time_column])

        if time_column == "time":
            ref_df["unix_timestamp"] = ref_df[time_column].astype("int64") // 10**9
        else:
            ref_df[f"unix_{time_column}"] = ref_df[time_column].astype("int64") // 10**9

    return ref_df
