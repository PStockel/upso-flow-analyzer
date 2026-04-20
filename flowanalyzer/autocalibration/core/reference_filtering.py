"""This module contains functions for detecting and filtering outliers in reference data."""

from logging import Logger

import numpy as np
import polars as pl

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


def _get_segments(well_ids: list | np.ndarray) -> np.ndarray:
    """
    Assign segment IDs to consecutive runs of the same value (including None).

    Each time a value changes from the previous element, a new segment begins
    with an incremented integer ID.

    Args:
        well_ids: List of well IDs or None values to segment.

    Returns:
        Array of integer segment IDs, same length as input.

    Example:
        _get_segments(['A', 'A', None, None, 'B', 'B', 'A'])
        array([0, 0, 1, 1, 2, 2, 3])
    """
    if len(well_ids) == 0:
        return np.array([], dtype=int)

    well_ids_array = np.asarray(well_ids, dtype=object)

    # Mark the first element as the start of the first segment and detect
    # subsequent segment starts by comparing each value with its predecessor.
    changes = np.empty(len(well_ids_array), dtype=bool)
    changes[0] = True
    changes[1:] = well_ids_array[1:] != well_ids_array[:-1]

    return np.cumsum(changes, dtype=int) - 1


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

    flowrate_arrays = np.array([flowdata.flowrate for flowdata in flowdata_list])
    timestamp_arrays = np.array([flowdata.timestamp for flowdata in flowdata_list])
    well_ids = [flowdata.well_id for flowdata in flowdata_list]

    segment_ids = _get_segments(well_ids)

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
    moving_average_duration: float,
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
        moving_average_duration (float): Duration of the window for segment-wise low-pass filtering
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
            filter_window_duration=moving_average_duration,
            logger=logger,
        )

    if not flowdata_list:
        raise ValueError("All reference data points were filtered out as outliers.")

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
    well_ids = [flowdata.well_id for flowdata in flowdata_list]
    units = [flowdata.unit for flowdata in flowdata_list]
    segment_ids = _get_segments(well_ids)

    df = pl.DataFrame(
        {
            "flowrate": flowrate_arrays,
            "timestamp": timestamp_arrays,
            "well_id": well_ids,
            "segment": segment_ids,
            "unit": units,
        }
    )

    df = df.sort(["segment", "timestamp"])

    threshold_factor = 0.5  # This factor was tuned based on the expected noise level in the data

    result_frames = []
    for segment_id, segment_group in df.group_by("segment", maintain_order=True):
        segment_group_ = segment_group.clone()

        # Convert timestamp to datetime for rolling window
        segment_group_ = segment_group_.with_columns(
            pl.from_epoch(pl.col("timestamp"), time_unit="s").alias("dt_timestamp")
        )

        # Sort by datetime for rolling operations
        segment_group_ = segment_group_.sort("dt_timestamp")

        # Calculate mean flowrate for residual threshold
        flowrates_mean = segment_group_["flowrate"].mean()
        residual_threshold = flowrates_mean * threshold_factor

        # Time-based moving average using rolling window
        # Convert window duration to string format (e.g., "300s" for 300 seconds)
        window_str = f"{int(filter_window_duration)}s"

        segment_group_ = segment_group_.with_columns(
            pl.col("flowrate")
            .rolling_mean_by("dt_timestamp", window_size=window_str, closed="both")
            .alias("moving_avg_temp")
        )

        # Calculate residuals
        segment_group_ = segment_group_.with_columns(
            (pl.col("flowrate") - pl.col("moving_avg_temp")).alias("residual")
        )

        # Check if residuals are within threshold
        residuals_mean = segment_group_["residual"].abs().mean()

        if residuals_mean < residual_threshold:
            segment_group_ = segment_group_.with_columns(
                pl.col("moving_avg_temp").alias("moving_avg")
            )
        else:
            segment_group_ = segment_group_.with_columns(pl.col("flowrate").alias("moving_avg"))

        result_frames.append(segment_group_.drop(["moving_avg_temp", "residual"]))

    filtered_df = pl.concat(result_frames, how="diagonal")

    # Create filtered flowdata list
    filtered_flowdata = [
        FlowData(
            phase_name=phase,
            flowrate=row["moving_avg"],
            timestamp=row["timestamp"],
            well_id=row["well_id"],
            unit=row["unit"],
        )
        for row in filtered_df.to_dicts()
    ]
    return filtered_flowdata
