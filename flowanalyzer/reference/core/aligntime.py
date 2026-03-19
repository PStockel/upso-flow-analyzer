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


def align_time_dataframe(
    dataframe: pd.DataFrame,
    align_time_config: AlignTimeConfig,
    time_columns: list[str] = ["time"],
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """
    Prepare regularized time column for the reference group.
    This includes selecting data within a time window, and computing Unix timestamps.
    Args:
        df: The DataFrame containing the data to be aligned.
        align_time_config: Configuration parameters for time alignment operations.
            - time_window: Configuration for selecting data within a time window.
            - compute_unix_timestamp: Configuration for adding Unix timestamp columns.
        logger: Logger for logging information during the time alignment process.
    Returns:
        A DataFrame with the aligned time data.
    """

    if align_time_config.compute_unix_timestamp:
        if logger:
            logger.info("Computing Unix timestamps")
        df = compute_unix_timestamp(
            dataframe=dataframe,
            source_tz=align_time_config.compute_unix_timestamp.timezone,
            time_columns=time_columns,
        )

    if align_time_config.time_window:
        if logger:
            logger.info("Selecting data within time window")
        if len(time_columns) == 1:
            start_time_column = f"unix_{time_columns[0]}"
            end_time_column = f"unix_{time_columns[0]}"
        else:
            start_time_column = f"unix_{time_columns[0]}"
            end_time_column = f"unix_{time_columns[1]}"
        df = get_time_windowed_data(
            dataframe=df,
            start_time=align_time_config.time_window.start_time,
            end_time=align_time_config.time_window.stop_time,
            start_time_column=start_time_column,
            end_time_column=end_time_column,
        )

    return df


### Utility functions for time alignment ###
def get_time_windowed_data(
    dataframe: pd.DataFrame,
    start_time: str,
    end_time: str,
    start_time_column: str = "unix_timestamp",
    end_time_column: str = "unix_timestamp",
) -> pd.DataFrame:
    """
    Select reference data by a time window.
    Args:
        dataframe: The DataFrame to filter.
        start_time: The start time of the window (inclusive).
        end_time: The end time of the window (inclusive).
        start_time_column: The name of the column containing the start time (in Unix timestamp).
        end_time_column: The name of the column containing the end time (in Unix timestamp).
    Returns:
        A DataFrame filtered by the specified time window.
    """
    # Identify time column and rename it to 'time' for consistency

    if start_time:
        start_ts = pd.to_datetime(start_time).timestamp()
        dataframe = dataframe[dataframe[start_time_column].astype("int64") >= start_ts]
    if end_time:
        end_ts = pd.to_datetime(end_time).timestamp()
        dataframe = dataframe[dataframe[end_time_column].astype("int64") <= end_ts]

    return dataframe


def _is_time_column(name: str) -> bool:
    return any(keyword in name.lower() for keyword in CUSTOM_TIMESTAMP_COLUMN)


def compute_unix_timestamp(
    dataframe: pd.DataFrame, source_tz: str, time_columns: list[str] = ["time"]
) -> pd.DataFrame:
    """
    Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        dataframe: The DataFrame with timestamp columns.
        source_tz: The timezone of the input timestamps.
    Returns:
        A DataFrame with an additional 'unix_timestamp' column converted from the 'time' column.
    """
    df = dataframe.copy()

    for time_column in time_columns:
        if not pd.api.types.is_datetime64_any_dtype(df[time_column]):
            df[time_column] = pd.to_datetime(df[time_column], errors="coerce")

        # Drop completely unparsable rows up front
        df = df.dropna(subset=[time_column])

        if df[time_column].dt.tz is None:
            if source_tz is None:
                raise ValueError("Source timezone must be specified for naive datetime data.")
            df[time_column] = df[time_column].dt.tz_localize(source_tz, ambiguous="NaT")
        df[time_column] = df[time_column].dt.tz_convert(STANDARD_TIMEZONE)

        # Drop any NaT created by DST ambiguity before integer conversion
        df = df.dropna(subset=[time_column])

        if time_column == "time":
            df["unix_timestamp"] = df[time_column].astype("int64") // 10**9
        else:
            df[f"unix_{time_column}"] = df[time_column].astype("int64") // 10**9

    return df
