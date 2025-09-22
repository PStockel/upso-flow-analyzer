"""Time window operations for reference data."""

import logging

import numpy as np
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
    if align_time_config.align_time_to_interval:
        reference_data = select_longest_15min_cadence_run_unix(
            reference_data,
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


def select_longest_15min_cadence_run_unix(
    reference_data: pd.DataFrame,
    ts_col: str = "unix_timestamp",
    target_seconds: int = 900,
    tolerance_seconds: int = 60,
    require_both_neighbors: bool = False,  # if True, stricter cadence check
) -> pd.DataFrame:
    """
    Keep the longest contiguous run where consecutive unix timestamps follow ~15-min cadence.
    On ties (same length), keeps the earliest run.
    Args:
        reference_data: DataFrame with a unix timestamp column.
        ts_col: Name of the unix timestamp column.
        target_seconds: Target cadence in seconds (default 900s = 15min).
        tolerance_seconds: Allowed deviation from target cadence (default ±60s).
        require_both_neighbors: If True, a row is valid only if both neighbors
            are within the cadence tolerance. If False, only one neighbor is needed.
    """
    if reference_data.empty:
        return reference_data.copy()

    work = reference_data.copy()
    work[ts_col] = pd.to_numeric(work[ts_col], errors="coerce")
    work = work.dropna(subset=[ts_col])
    if work.empty:
        return work

    work = work.sort_values(ts_col).reset_index(drop=True)

    ts = work[ts_col]
    prev_gap = ts.diff()  # seconds to previous row
    next_gap = ts.shift(-1) - ts  # seconds to next row

    lo = target_seconds - tolerance_seconds
    hi = target_seconds + tolerance_seconds
    ok_prev = (prev_gap >= lo) & (prev_gap <= hi)
    ok_next = (next_gap >= lo) & (next_gap <= hi)

    valid = (ok_prev & ok_next) if require_both_neighbors else (ok_prev | ok_next)
    valid = valid.fillna(False)

    if not valid.any():
        return work.iloc[0:0].copy()

    # Find longest contiguous True run in `valid` (earliest wins on ties)
    v = valid.to_numpy()
    starts = np.flatnonzero(v & np.r_[True, ~v[:-1]])
    ends = np.flatnonzero(v & np.r_[~v[1:], True])
    lengths = ends - starts + 1
    best_idx = int(np.argmax(lengths))  # earliest on tie
    s, e = int(starts[best_idx]), int(ends[best_idx])

    result = work.iloc[s : e + 1]
    return result.reset_index(drop=True)
