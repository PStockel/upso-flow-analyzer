"""Time window operations for reference data."""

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
    This includes selecting data within a time window, computing Unix timestamps,
    and aligning time to regular intervals.
    """
    reference_data = reference_group.data.copy()
    print(len(reference_data))
    if align_time_config.time_window:
        logger.info("Selecting data within time window")
        reference_data = get_time_windowed_data(
            reference_data=reference_data,
            time_column=align_time_config.time_window.time_column,
            start_time=align_time_config.time_window.start_time,
            end_time=align_time_config.time_window.end_time,
        )
        print("========== get_time_windowed_data ==========")
        print(len(reference_data))
    if align_time_config.compute_unix_timestamp:
        logger.info("Computing Unix timestamps")
        reference_data = compute_unix_timestamp(
            reference_data=reference_data,
            time_column=align_time_config.compute_unix_timestamp.time_column,
            timezone=align_time_config.compute_unix_timestamp.timezone,
        )
        print("========== compute_unix_timestamp ==========")
        print(len(reference_data))
    if align_time_config.align_time_to_interval:
        reference_data = keep_largest_segment(
            df=reference_data,
        )
        print("========== keep_largest_segment ==========")
        print(len(reference_data))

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
    """Standardize timestamp columns by converting them to a consistent timezone and format.
    Args:
        reference_data: The DataFrame with "time" columns.
        params: Configuration parameters for standardizing timestamps.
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


def keep_largest_segment(
    df: pd.DataFrame,
    time_col: str = "time",
    min_minutes: int = 10,
    max_minutes: int = 20,
    reset_indices: bool = True,
) -> pd.DataFrame:
    """
    From the input DataFrame, identify segments where consecutive rows have time gaps
    within [min_minutes, max_minutes]. Return the largest such segment. If no segments
    are found, return an empty DataFrame with the same columns.
    """
    segments = _split_by_time_gap(
        df,
        time_col=time_col,
        min_minutes=min_minutes,
        max_minutes=max_minutes,
        reset_indices=reset_indices,
    )
    if not segments:
        return df.iloc[0:0].copy()
    return max(segments, key=len)


def _split_by_time_gap(
    df: pd.DataFrame,
    time_col: str = "time",
    min_minutes: int = 14,
    max_minutes: int = 16,
    reset_indices: bool = True,
) -> list[pd.DataFrame]:
    """
    Split a DataFrame into smaller DataFrames where each consecutive pair of rows
    has a time gap within [min_minutes, max_minutes]. If a gap falls outside this
    range, a new segment starts at the later row. Segments with a single row are allowed.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (must contain `time_col`).
    time_col : str, default "time"
        Column name with timestamps (string or datetime). Timezone-aware is fine.
    min_minutes : int, default 14
        Inclusive lower bound for the gap in minutes.
    max_minutes : int, default 16
        Inclusive upper bound for the gap in minutes.
    sort_time : bool, default True
        If True, sort by `time_col` before splitting.
    reset_indices : bool, default True
        If True, reset the index in each returned segment.

    Returns
    -------
    list[pd.DataFrame]
        list of DataFrames (segments) in temporal order.
    """
    if df.empty:
        return []

    # Ensure datetime dtype (handles strings like "...+00:00")
    times = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    work = df.copy()
    work[time_col] = times

    work = work.sort_values(time_col)

    # Compute consecutive time deltas
    delta = work[time_col].diff()  # Timedelta between current and previous row

    # Determine where a new group should start:
    #  - at the first row (NaT diff)
    #  - whenever the gap is NOT within [min, max] minutes
    min_td = pd.Timedelta(minutes=min_minutes)
    max_td = pd.Timedelta(minutes=max_minutes)
    gap_ok = (delta >= min_td) & (delta <= max_td)
    new_segment = delta.isna() | (~gap_ok)

    # Cumulative sum of segment starts becomes a group id
    group_id = new_segment.cumsum()

    # Split into segments
    segments = []
    for _, part in work.groupby(group_id, sort=False):
        segments.append(part.reset_index(drop=True) if reset_indices else part)

    return segments
