"""helper function for evalauting datasets"""

from datetime import datetime, timezone

import numpy as np
from scipy import interpolate


def get_datetime(timestamps: np.ndarray):
    """
    Convert timestamps to datetime objects.

    Args:
        timestamps (np.ndarray): Array of timestamps in seconds since epoch.

    Returns:
        list: List of datetime objects.
    """
    return [
        datetime.fromtimestamp(int(ts), tz=timezone.utc).replace(second=0, microsecond=0)
        for ts in timestamps
    ]


def find_overlapping_timebase(dt: float, base_time: np.ndarray, timestamps_list: list[np.ndarray]):
    """
    Find the overlapping timebase between the base time and a list of timestamp arrays.

    Args:
        dt (float): The maximum allowed time difference for overlaps.
        base_time (np.ndarray): The base time array.
        timestamps_list (list[np.ndarray]): A list of timestamp arrays to find overlaps with.

    Returns:
        np.ndarray: The overlapping timebase.
    """
    for timestamps in timestamps_list:
        diffs = np.abs(base_time[:, None] - timestamps[None, :])
        mask = np.any(diffs <= dt, axis=1)
        base_time = base_time[mask]

    return base_time


def interp_data(x_data: np.ndarray, x_time: np.ndarray, y_time: np.ndarray):
    """
    Interpolate the input data to the output time grid.

    Args:
        x_data (np.ndarray): Input data.
        x_time (np.ndarray): Time data corresponding to input data.
        y_time (np.ndarray): Time data corresponding to output data.

    Returns:
        x_data (np.ndarray): interpolated data
    """

    # interpolate separator data to flowmeter measurement rate
    f = interpolate.interp1d(
        np.squeeze(x_time), np.squeeze(x_data), axis=0, fill_value="extrapolate"
    )

    return f(y_time)
