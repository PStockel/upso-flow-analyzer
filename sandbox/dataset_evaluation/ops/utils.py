"""helper function for evalauting datasets"""

import csv
from datetime import datetime, timezone
from io import BytesIO, TextIOWrapper

import numpy as np
import pandas as pd
from scipy import interpolate
from scipy.stats import pearsonr

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import interpolate_reference_data
from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.preprocess_reference.core.constants import CONVERTERS, SCALAR_FACTORS


def moving_std(signal: np.ndarray, window_length: int) -> np.ndarray:
    """
    Calculate the moving standard deviation of a 1D signal.

    Parameters:
    - signal: array-like, the input signal.
    - window_length: int, the size of the moving window.

    Returns:
    - std_signal: np.ndarray, the moving standard deviation with same length as input.
    """
    signal = np.asarray(signal)

    if window_length < 1:
        raise ValueError("window_length must be at least 1")
    if window_length > len(signal):
        raise ValueError("window_length cannot be greater than the signal length")

    # Use 'valid' mode then pad to maintain same length
    half_window = window_length // 2
    std_valid = np.array(
        [np.std(signal[i : i + window_length]) for i in range(len(signal) - window_length + 1)]
    )

    # Pad to get the same length as input
    pad_left = half_window
    pad_right = len(signal) - len(std_valid) - pad_left
    std_full = np.pad(std_valid, (pad_left, pad_right), mode="edge")

    return std_full


def moving_mean(signal: np.ndarray, window_length: int) -> np.ndarray:
    """
    Calculate the moving mean of a 1D signal.

    Parameters:
    - signal: array-like, the input signal.
    - window_length: int, the size of the moving window.

    Returns:
    - std_signal: np.ndarray, the moving standard deviation with same length as input.
    """
    signal = np.asarray(signal)

    if window_length < 1:
        raise ValueError("window_length must be at least 1")
    if window_length > len(signal):
        raise ValueError("window_length cannot be greater than the signal length")

    # Use 'valid' mode then pad to maintain same length
    half_window = window_length // 2
    mm_valid = np.array(
        [np.mean(signal[i : i + window_length]) for i in range(len(signal) - window_length + 1)]
    )

    # Pad to get the same length as input
    pad_left = half_window
    pad_right = len(signal) - len(mm_valid) - pad_left
    mm_full = np.pad(mm_valid, (pad_left, pad_right), mode="edge")

    return mm_full


def extract_direct_signal_features(
    bscans: list[BScan],
) -> dict[str, list]:
    """
    Extract direct signal features from B-scan data.

    Args:
        bscans (list[BScan]): List of BScan objects.

    Returns:
        dict[str, list]: Dictionary mapping measurement names to extracted feature arrays.
    """

    features = {"envelope_max_idx": [], "phase_of_max": [], "magnitude_of_max": []}
    window_len = 4

    for bscan in bscans:
        envelope_max_idx = np.round(
            np.squeeze(np.mean(np.argmax(abs(bscan.scan_data), axis=2), axis=1)).astype(int)
        )
        phase_of_max = np.squeeze(
            np.mean(
                np.angle(bscan.scan_data[np.arange(bscan.scan_data.shape[0]), :, envelope_max_idx]),
                axis=1,
            )
        )
        magnitude_of_max = np.squeeze(
            np.mean(
                np.abs(bscan.scan_data[np.arange(bscan.scan_data.shape[0]), :, envelope_max_idx]),
                axis=1,
            )
        )

        envelope_window = np.array(
            [
                abs(
                    bscan.scan_data[
                        idx,
                        :,
                        envelope_max_idx[idx] - window_len : envelope_max_idx[idx]
                        + (window_len + 1),
                    ]
                )
                for idx in range(bscan.scan_data.shape[0])
            ]
        )
        envelope_max_idx = np.mean(
            np.sum(envelope_window * np.arange(-window_len, window_len + 1), axis=2)
            / np.sum(envelope_window, axis=2)
            + envelope_max_idx[:, np.newaxis],
            axis=1,
        )
        features["envelope_max_idx"].append(envelope_max_idx)
        features["phase_of_max"].append(phase_of_max)
        features["magnitude_of_max"].append(magnitude_of_max)

    return features


def detect_well_changes(timestamps, signals):
    """
    Detect well changes based on time gaps and signal changes.
    Args:
        timestamps (np.ndarray): Array of timestamps in seconds.
        signals (list[np.ndarray]): List of signal arrays.
    Returns:
        well_change_idx (np.ndarray): Indices where well changes are detected.
    """
    time_change_threshold = 35 * 60  # 35 minutes
    signal_change_threshold = 0.1
    window_length = 5

    well_change_idx = []
    for signal in signals:
        signal_moving_mean = moving_mean(signal, window_length)
        signal_moving_std = moving_std(signal, window_length)
        for i in range(1, len(timestamps)):
            if (
                (timestamps[i] - timestamps[i - 1] > time_change_threshold)
                or (
                    i > window_length
                    and (signal_moving_mean[i] - signal_moving_mean[i - window_length])
                    / signal_moving_mean[i]
                    > signal_change_threshold
                )
                or (
                    i > window_length
                    and (signal_moving_std[i] - signal_moving_std[i - window_length])
                    / signal_moving_std[i]
                    > signal_change_threshold
                )
            ):
                well_change_idx.append(i)

    well_change_idx = np.insert(well_change_idx, 0, 0)

    well_change_idx = np.sort(well_change_idx)
    min_well_time = 12 * 3600  # 12 hours
    well_change_idx = np.array(well_change_idx)[
        np.diff(timestamps[well_change_idx], prepend=0) > min_well_time
    ]

    return well_change_idx


def timebased_movmean(
    timestamps: np.ndarray, values: np.ndarray, window_duration: int
) -> np.ndarray:
    """
    calculated moving mean, while considering their timestamps

    Args:
        timestamps (np.ndarray): input timestamps
        values (np.ndarray): input data
        window_duration (int): window length

    Returns:
        values_mm (np.ndarray): moving mean
    """

    values_mm = values.copy()
    for index in range(len(values)):
        t0 = timestamps[index] - window_duration / 2
        t1 = timestamps[index] + window_duration / 2
        indices = np.where((timestamps >= t0) & (timestamps <= t1))[0]
        values_mm[index] = np.mean(values[indices])

    return values_mm


def save_data_to_csv(data_storage: DataStorage, file_path: str, data: dict[str, np.ndarray]):
    """
    Save data to a CSV file.

    Args:
        filename (str): The name of the file to save the data to.
        data (dict): A dictionary containing the data to save.
    """

    with BytesIO() as buffer:
        with TextIOWrapper(buffer, encoding="utf-8", write_through=True, newline="") as f:
            writer = csv.writer(f, delimiter=",")

            header = list(data.keys())
            writer.writerow(header)

            num_rows = len(list(data.values())[0])  # noqa RUF015
            for i in range(num_rows):
                row = [data[key][i] for key in data.keys()]
                writer.writerow(row)

            f.flush()
            buffer.seek(0)
            data_storage.put(file_path, buffer)
    print(f"Data saved to {data_storage.base_path}/{file_path}")


def convert_unit(array: np.ndarray, old_unit: str, new_unit: str) -> np.ndarray:
    """Apply a conversion to a numeric series, using scalar or custom converters."""
    ou, nu = old_unit.lower(), new_unit.lower()

    series = pd.Series(array)
    if ou == nu:
        return series.to_numpy()

    key = (ou, nu)
    if key in CONVERTERS:
        return CONVERTERS[key](series)

    factor = SCALAR_FACTORS.get(key)
    if factor is not None:
        return (series.astype(float) * factor).to_numpy()

    # Handle simple rate conversions like 'bbl/day' -> 'm3/day' by splitting volume part
    if "/" in ou and "/" in nu:
        vol_old, per_old = ou.split("/", 1)
        vol_new, per_new = nu.split("/", 1)
        key = (vol_old, vol_new)
        if key in CONVERTERS:
            series = CONVERTERS[key](series)
        elif key in SCALAR_FACTORS:
            f = SCALAR_FACTORS.get((vol_old, vol_new))
            if f is not None:
                series = series.astype(float) * f

        if per_old == "d" and per_new == "h":
            return (series.astype(float) * 24).to_numpy()
        elif per_old == "h" and per_new == "d":
            return (series.astype(float) / 24).to_numpy()
        elif per_old == per_new:
            return series.astype(float).to_numpy()
        



    return series.to_numpy()

def combine_to_liquid(
    reference_data: dict[str, list[FlowData]], separator_sampling_time: int = 900
):
    """
    Interpolate reference data to a common time base.
    Args:
        reference_data (dict[str, list[FlowData]]): The reference data to interpolate.
        separator_sampling_time (int): The sampling time for the separator.
    Returns:
        dict[str, list[FlowData]]: The interpolated reference data.
    """
    reference_data = interpolate_reference_data(
        reference_flowdata=reference_data,
        separator_sampling_time=separator_sampling_time,
    )

    reference_data["liquid"] = [
        FlowData(
            phase_name="liquid",
            timestamp=reference_data["water"][idx].timestamp,
            flowrate=reference_data["water"][idx].flowrate + reference_data["oil"][idx].flowrate,
        )
        for idx in range(len(reference_data["water"]))
    ]
    del reference_data["water"]
    del reference_data["oil"]
    return reference_data


def evaluate_estimations(
    estimated_flowrates: dict[str, np.ndarray], references_flowrates: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """
    Evaluate the flow estimations against the reference data.
    Args:
        estimations (FlowData): The flow estimations to evaluate.
        references (FlowData): The reference flow data to compare against.
    Returns:
        dict: A dictionary containing evaluation metrics such as RMS and correlation.
    """

    estimation_results = {}
    for phase, flowdata_estimations_per_phase in estimated_flowrates.items():
        rms = np.sqrt(
            np.mean(
                (np.squeeze(flowdata_estimations_per_phase) - references_flowrates[phase]) ** 2
            ),
        )
        estimation_results[phase] = {"rms": rms}
        corr = pearsonr(
            np.squeeze(flowdata_estimations_per_phase), np.squeeze(references_flowrates[phase])
        )
        estimation_results[phase]["correlation"] = corr[0]
        estimation_results[phase]["p_value"] = corr[1]

    return estimation_results


def get_datetime(timestamps: np.ndarray):
    """
    Convert timestamps to datetime objects.

    Args:
        timestamps (np.ndarray): Array of timestamps in seconds since epoch.

    Returns:
        list: List of datetime objects.
    """
    return np.array(
        [
            datetime.fromtimestamp(int(ts), tz=timezone.utc).replace(second=0, microsecond=0)
            for ts in timestamps
        ]
    )


def find_overlapping_timebase(dt: float, base_time: np.ndarray, timestamps_list: list[np.ndarray]):
    """
    Find the overlapping timebase between the base time and a list of timestamp arrays.

    Args:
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
