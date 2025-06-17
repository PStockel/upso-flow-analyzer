"""Convert the predicted and ground-truth flow series (times_p and values_p) into unit time
by interpolation or integration."""

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from flowanalyzer.benchmarking.configs import (
    ConvertToUnitGridConfig,
)


def convert_to_unit_grid_interpolation(
    config_obj: ConvertToUnitGridConfig,
    ground_truths: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Converts the predicted and ground-truth flow series into unit time by interpolating.

    Args:
        config_obj: Configuration object for the interpolation.
        ground_truths (pd.DataFrame): DataFrame with ground truth values and timestamps.
        predictions (pd.DataFrame): DataFrame with predicted values and timestamps.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: DataFrames with interpolated values in unit time grid.

    Raises:
        Exception: If interpolation results in a mismatch of timestamps between ground-truth and
            predictions.
    """

    timestamps = get_aligned_timestamps(
        first_df=ground_truths,
        second_df=predictions,
        allowed_time_diff=config_obj.allowed_time_diff,
        delta_t_unit=config_obj.delta_t_unit,
    )

    ground_truth_interpolated = interpolate_data(
        data=ground_truths,
        timestamps=timestamps,
        kind=config_obj.kind,
        extrapolate=config_obj.extrapolate,
    )

    prediction_interpolated = interpolate_data(
        data=predictions,
        timestamps=timestamps,
        kind=config_obj.kind,
        extrapolate=config_obj.extrapolate,
    )

    if prediction_interpolated.shape != ground_truth_interpolated.shape:
        raise Exception(
            f"Mismatch of timestamps between ground-truth and predictions. "
            f"Ground-truth timestamps shape: {ground_truth_interpolated.shape}, "
            f"Prediction timestamps shape: {prediction_interpolated.shape}"
        )

    return ground_truth_interpolated, prediction_interpolated


def interpolate_data(
    data: pd.DataFrame, timestamps: np.ndarray, kind: str, extrapolate: bool = False
) -> pd.DataFrame:
    """
    Interpolates the data in the DataFrame to the specified timestamps.

    Args:
        data (pd.DataFrame): DataFrame with the data to be interpolated.
        timestamps (np.ndarray): Array of timestamps to interpolate the data to.
        kind (str): Type of interpolation (e.g. 'linear').
        extrapolate (bool): Whether to extrapolate the values outside the range of the input data.

    Returns:
        pd.DataFrame: DataFrame with interpolated values at the specified timestamps.
    """
    time_col_pred = get_timestamp_col(data.columns)
    data_interpolated = {}
    for column in data.columns:
        if column == time_col_pred:
            data_interpolated[column] = timestamps
        else:
            interpolation = interp1d(
                x=data[time_col_pred],
                y=data[column],
                kind=kind,
                fill_value="extrapolate" if extrapolate else 0,
                bounds_error=False,
            )
            data_interpolated[column] = interpolation(timestamps)
    return pd.DataFrame(data_interpolated)


def get_timestamp_col(columns: list[str]) -> str:
    """
    Returns the name of the timestamp column from the given list of columns.

    Args:
        columns (list): List of column names.

    Returns:
        str: Name of the timestamp column.
    """
    timestamp_cols = [col for col in columns if "timestamp" in col.lower() or "time" in col.lower()]
    if len(timestamp_cols) == 1:
        return timestamp_cols[0]
    elif len(timestamp_cols) > 1:
        raise ValueError(
            f"Multiple timestamp columns found: {timestamp_cols}. "
            "Please ensure there is only one timestamp column."
        )
    else:
        raise ValueError("No timestamp column found in the provided columns.")


def get_aligned_timestamps(
    first_df: pd.DataFrame,
    second_df: pd.DataFrame,
    allowed_time_diff: float = 60.0,
    delta_t_unit: float = 1.0,
) -> np.ndarray:
    """
    Aligns the timestamps of two dataframes to a unit time grid.

    Args:
        first_df (pd.DataFrame): DataFrame with timestamp (unix time) column to align.
        second_df (pd.DataFrame): DataFrame with timestamp (unix time) column to align.
        allowed_time_diff (float): allowed time difference between the two dataframes.
        delta_t_unit (float): sampling period of unit time

    Returns:
        np.ndarray: Array of aligned timestamps.

    Raises:
        Exception: If the time ranges of the ground-truth and prediction do not match within the
            allowed time difference.
    """
    time_col_1 = get_timestamp_col(first_df.columns)
    time_col_2 = get_timestamp_col(second_df.columns)
    if (
        np.abs(first_df[time_col_1].iloc[0] - second_df[time_col_2].iloc[0]) > allowed_time_diff
    ) or (
        np.abs(first_df[time_col_1].iloc[-1] - second_df[time_col_2].iloc[-1]) > allowed_time_diff
    ):
        raise Exception(
            f"Mismatch of time range between given dataframes. Time limits "
            f"first_df: {first_df[time_col_1].iloc[0]} - {first_df[time_col_1].iloc[-1]}. "
            f"Time limits "
            f"second_df: {second_df[time_col_2].iloc[0]} - {second_df[time_col_2].iloc[-1]}"
        )

    t_min, t_max = first_df[time_col_1].iloc[0], first_df[time_col_1].iloc[-1]
    number_timestamps = int(1.0 / delta_t_unit * (t_max - t_min))
    timestamps_aligned = np.linspace(t_min, t_max, number_timestamps)
    return timestamps_aligned


def convert_to_unit_grid_integration(
    ground_truths: pd.DataFrame,
    predictions: pd.DataFrame,
    allowed_time_diff: float = 60.0,
    skip_first_elements: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Wrapper method to convert the predicted and ground-truth flow series into unit time by
    integration.
    Finally, the first prediction and ground-truth values are discarded to improve accuracy.

    Args:
        ground_truths (pd.DataFrame): DataFrame with ground truth values and timestamps.
        predictions (pd.DataFrame): DataFrame with predicted values and timestamps.
        allowed_time_diff (float): Allowed time difference between ground-truth and predictions.
        skip_first_elements (bool): Whether to skip the first elements of the integrated
            DataFrames, because it is not known what IQ values contributed to it

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: DataFrames (ground truths and predictions) with
            integrated values in unit time grid.

    Raises:
        Exception: If ground-truth timestamp differences are shorter than prediction timestamp
            difference.
    """
    time_col_gt = get_timestamp_col(ground_truths.columns)
    time_col_pred = get_timestamp_col(predictions.columns)

    if (
        np.abs(ground_truths[time_col_gt].iloc[0] - predictions[time_col_pred].iloc[0])
        > allowed_time_diff
    ) or (
        np.abs(ground_truths[time_col_gt].iloc[-1] - predictions[time_col_pred].iloc[-1])
        > allowed_time_diff
    ):
        raise Exception(
            f"Mismatch of time range between ground-truth and predictions. "
            f"Time limits ground-truth: {ground_truths[time_col_gt].iloc[0]} - "
            f"{ground_truths[time_col_gt].iloc[-1]}. "
            f"Time limits predictions: {predictions[time_col_pred].iloc[0]} - "
            f"{predictions[time_col_pred].iloc[-1]}."
        )

    if np.mean(np.diff(ground_truths[time_col_gt])) < np.mean(np.diff(predictions[time_col_pred])):
        raise Exception(
            f"Mismatch of time difference. Ground-truth time difference must be longer than "
            f"prediction time difference. The time mean time differences of "
            f"ground-truths: {np.mean(np.diff(ground_truths[time_col_gt]))}. The time differences "
            f"of predictions: {np.mean(np.diff(predictions[time_col_pred]))}."
        )

    _ground_truths_processed_internal, _predictions_integrated_internal = segment_integration(
        ground_truths, predictions
    )

    if skip_first_elements:
        ground_truths_integrated = _ground_truths_processed_internal.iloc[1:]
        predictions_integrated = _predictions_integrated_internal.iloc[1:]
    else:
        ground_truths_integrated = _ground_truths_processed_internal
        predictions_integrated = _predictions_integrated_internal

    return ground_truths_integrated, predictions_integrated


def segment_integration(
    ground_truths_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Converts predicted flow series into integrated values over ground-truth time segments.
    Returns the ground-truths (unchanged) and the newly integrated predictions.

    Args:
        ground_truths_df (pd.DataFrame): DataFrame with ground truth values and timestamps.
        predictions_df (pd.DataFrame): DataFrame with predicted values and timestamps.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: DataFrames with integrated values.
    """
    time_col_gt = get_timestamp_col(ground_truths_df.columns)
    time_col_pred = get_timestamp_col(predictions_df.columns)

    predictions_integrated_df = pd.DataFrame({time_col_gt: ground_truths_df[time_col_gt]})

    for phase_col in [col for col in ground_truths_df.columns if col != time_col_gt]:
        # Array to store integrated values for the current phase (length N-1, for N-1 intervals)
        phase_integrated_values = np.zeros(ground_truths_df[time_col_gt].shape[0] - 1)

        for gt_idx in range(1, ground_truths_df[time_col_gt].shape[0]):
            min_time = ground_truths_df[time_col_gt].iloc[gt_idx - 1]
            max_time = ground_truths_df[time_col_gt].iloc[gt_idx]

            # Select prediction data within the current ground truth time interval
            condition = (predictions_df[time_col_pred] >= min_time) & (
                predictions_df[time_col_pred] < max_time
            )

            current_times = predictions_df[time_col_pred][condition]
            current_prediction_values = predictions_df[phase_col][condition]

            if len(current_times) > 1:
                # Perform numerical integration using the trapezoidal rule
                phase_integrated_values[gt_idx - 1] = np.trapz(
                    current_prediction_values, current_times, axis=0
                )
            else:
                # If only one or no data points, integration is 0 (or some other defined behavior)
                phase_integrated_values[gt_idx - 1] = 0

        # Pad with NaN for the first element to align with the full ground_truths_df time series
        # (N elements).
        # This makes the integrated column have the same number of rows as the time column.
        predictions_integrated_df[phase_col] = np.concatenate(([np.nan], phase_integrated_values))

    return ground_truths_df, predictions_integrated_df
