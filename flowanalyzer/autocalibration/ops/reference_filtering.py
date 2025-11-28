"""This module contains functions for detecting and filtering outliers in reference data."""

from logging import Logger
from typing import Optional

import numpy as np
import pandas as pd

from flowanalyzer.data.flow.flowdata import FlowData


def detect_median_outliers(
    signal: list | np.ndarray, window_size: int = 15, threshold: float = 3.0
) -> np.ndarray:
    """
    Detects local outliers in a 1D time signal by comparing each point to the local median
    within a specified window size. Points that deviate from the local median by more than
    the specified threshold (in MAD units) are considered outliers.

    Args:
        signal (array-like): 1D array of signal values.
        window_size (int): Number of samples in outlier detection window.
        threshold (float): Deviation threshold in MAD units to classify an outlier.
    Returns:
        np.ndarray: Boolean array indicating outlier positions.
    """
    signal = np.asarray(signal)
    signal_df = pd.Series(signal)

    local_median = signal_df.rolling(window_size, center=True, min_periods=3).median()
    mad = signal_df.rolling(window_size, center=True, min_periods=3).apply(
        lambda x: np.median(np.abs(x - np.median(x)))
    )

    deviation = np.abs(signal - local_median) / (mad + 1e-6)
    outlier_mask = deviation > threshold

    return outlier_mask


def detect_temporal_outliers(time: list | np.ndarray, threshold: float = 25 * 60) -> np.ndarray:
    """
    Identifies timestamps that are temporally isolated from both their preceding and
    succeeding neighbors by a time gap greater than the specified threshold.
    Args:
        time (array-like): 1D array of timestamps.
        threshold (float): Time difference threshold to classify an outlier in seconds
    Returns:
        np.ndarray: Boolean array indicating outlier positions.
    """
    outliers = time < 0
    for idx in range(1, len(time) - 1):
        if time[idx] - time[idx - 1] > threshold and time[idx + 1] - time[idx] > threshold:
            outliers[idx] = True
    outliers[0] = time[1] - time[0] > threshold
    outliers[-1] = time[-1] - time[-2] > threshold
    return outliers


def filter_reference(
    flowdata_list: list[FlowData], max_time_diff: float, window_size: int, logger: Optional[Logger]
) -> list[FlowData]:
    """
    Preprocesses reference flow data by removing temporal and median outliers.

    Args:
        flowdata_list (list[FlowData]): List of FlowData objects containing reference data.
        max_time_diff (float): Max time gap allowed
                       on both sides of a point before classifying it as an outlier.
                       (Default: 1500 seconds or 25 minutes).
        window_size (int): Number of samples in outlier detection window.
        logger (Optional[Logger]): Logger for warning messages.
    Returns:
        list[FlowData]: List of Flow data without flow or time outliers
    """

    flowrate_arrays = np.array([flowdata.flowrate for flowdata in flowdata_list])
    timestamp_arrays = np.array([flowdata.timestamp for flowdata in flowdata_list])

    average_time_diff = np.median(np.diff(np.sort(timestamp_arrays)))
    if max_time_diff < average_time_diff:
        raise ValueError(
            f"max_time_diff of {max_time_diff} seconds is set too low. It should be at larger than"
            f"the average time difference between the reference points "
            f"({average_time_diff} seconds)."
        )

    if window_size > 2 * 24 * 3600 / average_time_diff or window_size < 3600 / average_time_diff:
        raise ValueError(
            f"window_size of {window_size} is not appropriate for the given reference data. "
            f"Please choose a value between {int(3600 / average_time_diff)} (1 hour)"
            f"and {int(2 * 24 * 3600 / average_time_diff)} (2 days)."
        )

    # Detect outliers
    flowrate_outliers = detect_median_outliers(
        signal=flowrate_arrays, window_size=window_size, threshold=3.0
    )
    timestamp_outliers = detect_temporal_outliers(time=timestamp_arrays, threshold=max_time_diff)

    # Remove outliers from the original flowdata_list
    filtered_flowdata = [
        flowdata
        for flowdata, fr_outlier, ts_outlier in zip(
            flowdata_list, flowrate_outliers, timestamp_outliers
        )
        if not (fr_outlier or ts_outlier)
    ]

    if not filtered_flowdata:
        raise ValueError("All reference data points were filtered out as outliers.")
    return filtered_flowdata
