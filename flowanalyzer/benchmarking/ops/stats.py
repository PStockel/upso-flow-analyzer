"""Descriptive statistics of the flow series phases."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew


def compute_descriptive_statistics(phase_data: pd.DataFrame) -> dict:
    """
    Computes descriptive statistics of all phases of the given flow series.
    Descriptive statistics include:
    - count
    - mean
    - median
    - std
    - min
    - max
    - percentile_25
    - percentile_50
    - percentile_75
    - kurtosis
    - skewness

    Args:
        phase_data (pd.DataFrame): phase data to be evaluated

    Returns:
        phase_stats (dict) in format {phase_name: {stat_name: stat_value}}
    """
    if phase_data.empty:
        raise ValueError("Phase data is empty. Cannot compute statistics.")
    phase_descriptive_stats = {}

    for column in phase_data.columns:
        if "timestamp" in column.lower():
            # Skip timestamp columns
            continue
        cur_phase_data = phase_data[column]

        descriptive_stats = {
            "count": len(cur_phase_data),
            "mean": np.mean(cur_phase_data),
            "median": np.median(cur_phase_data),
            "std": np.std(cur_phase_data),
            "min": np.min(cur_phase_data),
            "max": np.max(cur_phase_data),
            "percentile_25": np.percentile(cur_phase_data, 25),
            "percentile_50": np.percentile(cur_phase_data, 50),
            "percentile_75": np.percentile(cur_phase_data, 75),
            "kurtosis": kurtosis(cur_phase_data),
            "skewness": skew(cur_phase_data),
        }
        # Remove unit from column name and reformat it
        output_colum = column.lower().split("[")[0].strip().replace(" ", "_")
        phase_descriptive_stats[output_colum] = descriptive_stats

    return phase_descriptive_stats
