"""Bandpass filter for frequency analysis of flow predictions."""

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from scipy.stats import pearsonr
from sklearn.metrics import root_mean_squared_error

from flowanalyzer.benchmarking.configs import FrequencyAnalysisConfig


def analyze_frequency(
    config_obj: FrequencyAnalysisConfig,
    ground_truths: pd.DataFrame,
    predictions: pd.DataFrame,
) -> dict[str, dict]:
    """
    Performs a frequency analysis of the predicted flow series against ground-truth flow series.

    Args:
        config_obj: Configuration object containing delta_t_unit.
        ground_truths (pd.DataFrame): DataFrame with ground truth values and timestamps.
        predictions (pd.DataFrame): DataFrame with predicted values and timestamps.

    Returns:
        dict: Dictionary of results of single predictions, formatted as
              {phase_idx: {stat_name: stat_value}}.
    """
    if ground_truths.empty:
        raise ValueError("Ground truths DataFrame is empty. Cannot perform frequency analysis.")
    if predictions.empty:
        raise ValueError("Predictions DataFrame is empty. Cannot perform frequency analysis.")

    frequencies = {
        "10_seconds": 1.0 / 10.0,
        "minute": 1.0 / 60.0,
        "hour": 1.0 / 3600.0,
        "day": 1.0 / (24 * 3600.0),
        "week": 1.0 / (7 * 24 * 3600.0),
        "month": 1.0 / (30 * 24 * 3600.0),
        "quarter": 1.0 / (3 * 30 * 24 * 3600.0),
    }

    phase_stats_dict = {}

    for phase in predictions.columns:
        if "timestamp" in phase.lower():
            continue
        stats = {}
        pvalues = {}
        rms_errors = {}
        mean_errors = {}
        max_errors = {}
        for _, (freq_interval_start, freq_interval_stop) in enumerate(
            zip(list(frequencies.keys())[:-1], list(frequencies.keys())[1:])
        ):
            sos_filter = butter(
                N=10,  # Define second-order section for current cutoff frequency
                Wn=[frequencies[freq_interval_stop], frequencies[freq_interval_start]],
                btype="bandpass",
                fs=1 / config_obj.delta_t_unit,
                output="sos",
            )
            phase_prediction_filtered = sosfiltfilt(sos=sos_filter, x=predictions[phase])

            phase_gt_filtered = sosfiltfilt(sos=sos_filter, x=ground_truths[phase])

            (
                stats[f"{freq_interval_start}-{freq_interval_stop}"],
                pvalues[f"{freq_interval_start}-{freq_interval_stop}"],
            ) = pearsonr(phase_prediction_filtered, phase_gt_filtered)

            (
                rms_errors[f"{freq_interval_start}-{freq_interval_stop}"],
                mean_errors[f"{freq_interval_start}-{freq_interval_stop}"],
                max_errors[f"{freq_interval_start}-{freq_interval_stop}"],
            ) = normalize_errors(
                ground_truth_filtered=phase_gt_filtered,
                prediction_filtered=phase_prediction_filtered,
            )
        phase_stats_dict[phase] = {
            "stats": stats,
            "pvalues": pvalues,
            "rms_errors": rms_errors,
            "mean_errors": mean_errors,
            "max_errors": max_errors,
        }

    return phase_stats_dict


def normalize_errors(
    ground_truth_filtered: np.ndarray, prediction_filtered: np.ndarray
) -> tuple[float, float, float]:
    """
    Normalizes the errors of the filtered predictions and ground-truth values.
    The errors are normalized by the mean and standard deviation of the filtered values.

    Args:
        ground_truth_filtered: Filtered ground truth data.
        prediction_filtered: Filtered prediction data.

    Returns:
        tuple: RMS error, mean error, max error of the filtered values.
    """
    # apply z-score for standardization (https://en.wikipedia.org/wiki/Standard_score)
    regular_maximum = 0.5 * (
        np.mean(prediction_filtered) + 3 * np.std(prediction_filtered)
    ) + 0.5 * (np.mean(ground_truth_filtered) + 3 * np.std(ground_truth_filtered))
    if regular_maximum == 0:
        rms_error = np.nan
        mean_error = np.nan
        max_error = np.nan
    else:
        rms_error = (
            root_mean_squared_error(prediction_filtered, ground_truth_filtered) / regular_maximum
        )
        mean_error = np.mean(np.abs(prediction_filtered - ground_truth_filtered)) / regular_maximum
        max_error = np.max(np.abs(prediction_filtered - ground_truth_filtered)) / regular_maximum
    return rms_error, mean_error, max_error
