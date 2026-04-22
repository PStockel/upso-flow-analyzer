"""
This module provides functions to align time in reference data.
"""

import logging
from datetime import datetime

import polars as pl

from flowanalyzer.reference.configs import AlignTimeConfig
from flowanalyzer.reference.core.constants import (
    STANDARD_TIMEZONE,
    TIME_PATTERNS,
)
from flowanalyzer.reference.core.schema import TIME_COLUMN, UNIX_TIME_COLUMN


def align_time_dataframe(
    dataframe: pl.DataFrame,
    align_time_config: AlignTimeConfig,
    time_columns: list[str] | None = None,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
    """
    Prepare regularized time column for the reference group.
    This includes selecting data within a time window, and computing Unix timestamps.
    Args:
        dataframe: The DataFrame containing the data to be aligned.
        align_time_config: Configuration parameters for time alignment operations.
            - start_time: The start time for the time window (inclusive).
            - stop_time: The end time for the time window (inclusive).
            - timezone: Configuration for the timezone to use when computing Unix timestamps.
        time_columns: List of column names to use as time columns.
            If None, defaults to [TIME_COLUMN].
        logger: Logger for logging information during the time alignment process.
    Returns:
        A DataFrame with the aligned time data.
    """

    if dataframe.is_empty():
        if logger:
            logger.warning("Input dataframe is empty. Skipping time alignment.")
        return dataframe

    if time_columns is None:
        time_columns = [TIME_COLUMN]

    df = compute_unix_timestamp(
        dataframe=dataframe,
        source_tz=align_time_config.timezone,
        time_columns=time_columns,
        logger=logger,
    )

    if align_time_config.start_time and align_time_config.stop_time:
        if logger:
            logger.info("Selecting data within time window")
        if len(time_columns) == 1:
            # Use UNIX_TIME_COLUMN constant for the primary time column
            start_time_column = (
                UNIX_TIME_COLUMN if time_columns[0] == TIME_COLUMN else f"unix_{time_columns[0]}"
            )
            end_time_column = start_time_column
        else:
            start_time_column = (
                UNIX_TIME_COLUMN if time_columns[0] == TIME_COLUMN else f"unix_{time_columns[0]}"
            )
            end_time_column = (
                UNIX_TIME_COLUMN if time_columns[1] == TIME_COLUMN else f"unix_{time_columns[1]}"
            )
        df = get_time_windowed_data(
            dataframe=df,
            start_time=align_time_config.start_time,
            end_time=align_time_config.stop_time,
            start_time_column=start_time_column,
            end_time_column=end_time_column,
        )

    return df


def rename_time_columns(dataframe: pl.DataFrame, timestamp_column: str) -> pl.DataFrame:
    """
    Rename time columns to standard names for consistency across reference groups.
    Args:
        dataframe: The DataFrame containing the time columns to rename.
        timestamp_column: The original name of the timestamp column in the input DataFrame.
    Returns:
        A DataFrame with renamed time columns.
    """
    rename_map = {}
    if timestamp_column in dataframe.columns:
        rename_map[timestamp_column] = TIME_COLUMN
    if f"unix_{timestamp_column}" in dataframe.columns:
        rename_map[f"unix_{timestamp_column}"] = UNIX_TIME_COLUMN
    if rename_map:
        dataframe = dataframe.rename(rename_map)
    return dataframe


### Utility functions for time alignment ###
def get_time_windowed_data(
    dataframe: pl.DataFrame,
    start_time: str,
    end_time: str,
    start_time_column: str = UNIX_TIME_COLUMN,
    end_time_column: str = UNIX_TIME_COLUMN,
) -> pl.DataFrame:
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
    if start_time:
        # Convert string to datetime and then to Unix timestamp
        start_ts = pl.select(pl.lit(start_time).str.strptime(pl.Datetime).dt.epoch("s")).item()
        dataframe = dataframe.filter(pl.col(start_time_column).cast(pl.Int64) >= start_ts)
    if end_time:
        end_ts = pl.select(pl.lit(end_time).str.strptime(pl.Datetime).dt.epoch("s")).item()
        dataframe = dataframe.filter(pl.col(end_time_column).cast(pl.Int64) <= end_ts)

    return dataframe


def compute_unix_timestamp(
    dataframe: pl.DataFrame,
    source_tz: str,
    time_columns: list[str] | None = None,
    logger: logging.Logger | None = None,
) -> pl.DataFrame:
    """
    Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        dataframe: The DataFrame with timestamp columns.
        source_tz: The timezone of the input timestamps.
        time_columns: List of column names to use as time columns.
            If None, defaults to [TIME_COLUMN].
        logger: Logger for logging information during the timestamp conversion process.
    Returns:
        A DataFrame with an additional 'unix_timestamp' column converted from the 'time' column.
    """
    df = dataframe

    if time_columns is None:
        time_columns = [TIME_COLUMN]

    for time_column in time_columns:
        if time_column not in df.columns:
            raise ValueError(f"Time column '{time_column}' not found in DataFrame.")

        # Drop completely unparsable rows up front
        df = df.drop_nulls(subset=[time_column])

        # Convert to datetime if not already
        if df[time_column].dtype != pl.Datetime:
            time_format = detect_datetime_formats_from_series(df[time_column])
            df = df.with_columns(
                pl.col(time_column).str.strptime(pl.Datetime, format=time_format, strict=False)
            )

        if df[time_column].dtype.time_zone is None:
            # Handle timezone: polars uses .dt.replace_time_zone() and .dt.convert_time_zone()
            if source_tz is None:
                raise ValueError("Source timezone must be specified for naive datetime data.")

            # Replace time zone (localize) then convert to standard timezone
            df = df.with_columns(
                pl.col(time_column)
                .dt.replace_time_zone(source_tz, ambiguous="earliest", non_existent="null")
                .dt.convert_time_zone(STANDARD_TIMEZONE)
            )
        elif logger:
            logger.info(
                f"Time column '{time_column}' already has timezone information. "
                f"Timezone is {df[time_column].dtype.time_zone}. "
                f"Skipping timezone conversion."
            )

        # Drop any null values created by timezone issues
        df = df.drop_nulls(subset=[time_column])

        # Convert to Unix timestamp (seconds since epoch)
        if time_column == TIME_COLUMN:
            df = df.with_columns(pl.col(time_column).dt.epoch("s").alias(UNIX_TIME_COLUMN))
        else:
            df = df.with_columns(pl.col(time_column).dt.epoch("s").alias(f"unix_{time_column}"))

    return df


def detect_datetime_formats_from_series(
    series: pl.Series,
    sample_size: int = 100,
) -> str:
    """
    Inspect a Polars string column and detect which datetime formats are present.

    Returns a string representing the most frequent datetime format detected.
    """

    # Get sample of non-null strings
    sample_series = series.drop_nulls().head(sample_size)

    # Count matches per pattern
    counts: dict[str, int] = {p: 0 for p in TIME_PATTERNS}

    for v in sample_series.to_list():
        if not isinstance(v, str):
            continue
        value = v.strip()
        if not value:
            continue
        for fmt in TIME_PATTERNS:
            try:
                datetime.strptime(value, fmt)
                counts[fmt] += 1
                break  # one format is enough for this sample
            except ValueError:
                continue

    # Filter out patterns that never matched
    counts = {fmt: c for fmt, c in counts.items() if c > 0}

    if not counts:
        raise ValueError(
            "Could not detect a datetime format for the provided series from the provided patterns"
        )

    # Return the pattern with the highest match count
    best_format = max(counts.items(), key=lambda kv: kv[1])[0]
    return best_format
