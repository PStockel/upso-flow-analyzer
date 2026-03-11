"""This module contains functions for detecting and filtering outliers in reference data."""

from logging import Logger

import numpy as np
import pandas as pd

from flowanalyzer.data.flow.flowdata import FlowData


def detect_median_outliers_in_segments(
    signal: list | np.ndarray, segment_ids: list | np.ndarray, mad_threshold: float = 3.0
) -> np.ndarray:
    """
    Detects local outliers in a 1D time signal by comparing each point to the local median
    within a specified window size. Points that deviate from the local median by more than
    the specified threshold (in MAD units) are considered outliers.

    Args:
        signal (array-like): 1D array of signal values.
        segment_ids (array-like): 1D array of segment identifiers corresponding to each
            signal value.
        mad_threshold (float): Deviation threshold in MAD units to classify an outlier.
    Returns:
        np.ndarray: Boolean array indicating outlier positions.
    """
    signal = np.asarray(signal)
    segment_ids = np.asarray(segment_ids)

    segment_set = np.unique(segment_ids)
    outlier_mask = np.zeros_like(signal, dtype=bool)
    for segment in segment_set:
        segment_mask = segment_ids == segment
        segment_signal = signal[segment_mask]

        segment_median = np.median(segment_signal)
        mad = np.median(np.abs(segment_signal - segment_median))

        deviation = np.abs(segment_signal - segment_median) / (mad + 1e-6)
        outlier_mask[segment_mask] = deviation > mad_threshold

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
    time = np.asarray(time)
    outliers = time < 0
    for idx in range(1, len(time) - 1):
        if time[idx] - time[idx - 1] > threshold and time[idx + 1] - time[idx] > threshold:
            outliers[idx] = True
    outliers[0] = time[1] - time[0] > threshold
    outliers[-1] = time[-1] - time[-2] > threshold
    return outliers


def remove_outliers_from_reference(
    flowdata_list: list[FlowData],
    max_time_diff: float,
    mad_outlier_threshold: float,
    logger: Logger | None,
) -> list[FlowData]:
    """
    Removes outliers from the reference flow data based on temporal isolation and deviation from
    the local median within segments.

    Args:
        flowdata_list (list[FlowData]): List of FlowData objects containing reference data.
        max_time_diff (float): Max time gap allowed on both sides of a point before classifying
            it as an outlier.
        mad_outlier_threshold (float): Deviation threshold in MAD units to classify a flowrate
            outlier.
        logger (Logger | None): Logger for warning messages.
    Returns:
        list[FlowData]: List of Flow data without flow or time outliers
    """

    segment_ids = [flowdata.segment for flowdata in flowdata_list]
    if np.any(None in segment_ids or -1 in segment_ids):
        if logger:
            logger.warning(
                "Some reference FlowData objects do not have valid segment IDs assigned. "
                "Skipping outlier detection."
            )
        return flowdata_list

    flowrate_arrays = np.array([flowdata.flowrate for flowdata in flowdata_list])
    timestamp_arrays = np.array([flowdata.timestamp for flowdata in flowdata_list])
    segment_ids = np.array([flowdata.segment for flowdata in flowdata_list])

    average_time_diff = np.median(np.diff(np.sort(timestamp_arrays)))
    if max_time_diff < average_time_diff:
        raise ValueError(
            f"max_time_diff of {max_time_diff} seconds is set too low. It should be at larger than"
            f"the average time difference between the reference points "
            f"({average_time_diff} seconds)."
        )

    flowrate_outliers = detect_median_outliers_in_segments(
        signal=flowrate_arrays, segment_ids=segment_ids, mad_threshold=mad_outlier_threshold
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
    return filtered_flowdata


def filter_reference(
    flowdata_list: list[FlowData],
    apply_outlier_removal: bool,
    max_time_diff: float,
    mad_outlier_threshold: float,
    apply_moving_average: bool,
    filter_window_duration: float,
    logger: Logger | None,
) -> list[FlowData]:
    """
    Preprocesses reference flow data by removing temporal and median outliers.

    Args:
        flowdata_list (list[FlowData]): List of FlowData objects containing reference data.
        apply_outlier_removal (bool): Whether to apply outlier removal based on temporal isolation
            and deviation from local median.
        max_time_diff (float): Max time gap allowed
                       on both sides of a point before classifying it as an outlier.
                       (Default: 1500 seconds or 25 minutes).
        mad_outlier_threshold (float): Deviation threshold in MAD units to classify a flowrate
            outlier.
        apply_moving_average (bool): Whether to apply a segment-wise time-based moving average
            filter.
        filter_window_duration (float): Duration of the window for segment-wise low-pass filtering
            in seconds.
        logger (Logger | None): Logger for warning messages.
    Returns:
        list[FlowData]: List of Flow data without flow or time outliers
    """

    if apply_outlier_removal:
        flowdata_list = remove_outliers_from_reference(
            flowdata_list=flowdata_list,
            max_time_diff=max_time_diff,
            mad_outlier_threshold=mad_outlier_threshold,
            logger=logger,
        )
    if not flowdata_list:
        raise ValueError("All reference data points were filtered out as outliers.")
    if apply_moving_average:
        flowdata_list = segmentwise_timebased_moving_average(
            flowdata_list=flowdata_list,
            filter_window_duration=filter_window_duration,
            logger=logger,
        )

    return flowdata_list


def segmentwise_timebased_moving_average(
    flowdata_list: list[FlowData], filter_window_duration: float, logger: Logger | None = None
) -> list[FlowData]:
    """
    Applies a low-pass filter to the flowrate data of each segment in the provided list of
    FlowData objects.

    Args:
        flowdata_list (list[FlowData]): List of FlowData objects to be filtered.
        filter_window_duration (float): Duration of the window for segment-wise low-pass filtering
            in seconds.
        logger (Logger | None): Logger for warning messages. Default is None.

    Returns:
        list[FlowData]: List of FlowData objects with filtered flowrate data.
    """

    if not flowdata_list:
        raise ValueError("Input flowdata_list is empty. Cannot apply moving average filter.")

    phase = flowdata_list[0].phase_name

    flowrate_arrays = np.array([flowdata.flowrate for flowdata in flowdata_list])
    timestamp_arrays = np.array([flowdata.timestamp for flowdata in flowdata_list])
    segment_ids = np.array([flowdata.segment for flowdata in flowdata_list])

    df = pd.DataFrame(
        {"flowrate": flowrate_arrays, "timestamp": timestamp_arrays, "segment": segment_ids}
    )

    df = df.sort_values(["segment", "timestamp"])

    threshold_factor = 0.5  # This factor was tuned based on the expected noise level in the data

    result_frames = []
    for _, segment_group in df.groupby("segment", sort=False):
        segment_group_ = segment_group.copy()

        segment_group_["dt_timestamp"] = pd.to_datetime(
            segment_group_["timestamp"], unit="s", utc=True
        )
        flowrates = segment_group_.set_index("dt_timestamp")["flowrate"]
        residual_threshold = flowrates.mean() * threshold_factor

        # timebased moving average
        moving_average = flowrates.rolling(
            window=pd.Timedelta(seconds=filter_window_duration),
            min_periods=1,
            center=True,
            # win_type="hamming"
        ).mean()
        residuals = flowrates - moving_average

        if residuals.abs().mean() < residual_threshold:
            segment_group_["moving_avg"] = moving_average.values
        else:
            segment_group_["moving_avg"] = flowrates.values
        result_frames.append(segment_group_.reset_index())

    filtered_df = pd.concat(result_frames, ignore_index=True)

    filtered_flowdata = [
        FlowData(
            phase_name=phase,
            flowrate=row["moving_avg"],
            timestamp=row["timestamp"],
            segment=row["segment"],
        )
        for _, row in filtered_df.iterrows()
    ]
    return filtered_flowdata
