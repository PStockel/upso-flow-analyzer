"""Time window operations for reference data."""

import logging

import pandas as pd

from flowanalyzer.preprocess_reference.configs import TimeWindowConfig
from flowanalyzer.preprocess_reference.constants import CUSTOM_TIMESTAMP_COLUMN
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup


def time_window_reference_data(
    reference_group: ReferenceDataGroup,
    time_window_config: TimeWindowConfig,
    logger: logging.Logger,
) -> ReferenceDataGroup:
    """
    Select reference data by a time window.
    """
    logger.info(f"Filtering reference data by time window: {time_window_config}")

    reference_data = reference_group.data.copy()

    # Identify time column and rename it to 'time' for consistency
    reference_data.columns = [
        "time" if _is_time_column(col) else col for col in reference_data.columns
    ]

    reference_data = select_by_time_range(
        reference_data=reference_data,
        time_col=time_window_config.time_column,
        start_time=time_window_config.start_time,
        end_time=time_window_config.end_time,
    )

    return ReferenceDataGroup(data=reference_data, unit=reference_group.unit)


def _is_time_column(name: str) -> bool:
    return any(keyword in name.lower() for keyword in CUSTOM_TIMESTAMP_COLUMN)


def select_by_time_range(
    reference_data: pd.DataFrame,
    time_col: str,
    start_time: str,
    end_time: str,
) -> pd.DataFrame:
    """
    Filters a DataFrame to include only rows within the specified start and end time.
    Args:
        reference_data: The input DataFrame.
        time_col: Column name containing time data.
        start_time: Start time in ISO format (optional).
        end_time: End time in ISO format (optional).
    Returns:
        DataFrame within the specified time range.
    """
    ref_df = reference_data.copy()
    ref_df[time_col] = pd.to_datetime(ref_df[time_col])
    if start_time:
        start_ts = pd.to_datetime(start_time).value
        ref_df = ref_df[ref_df[time_col].astype("int64") >= start_ts]
    if end_time:
        end_ts = pd.to_datetime(end_time).value
        ref_df = ref_df[ref_df[time_col].astype("int64") <= end_ts]

    return ref_df
