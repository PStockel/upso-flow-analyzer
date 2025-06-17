import numpy as np
import pandas as pd
import pytest

from flowanalyzer.benchmarking.ops.stats import compute_descriptive_statistics


def test_compute_descriptive_statistics():
    """
    Tests the compute_descriptive_statistics function with a sample DataFrame.
    """
    # Create a sample DataFrame
    data = {
        "Timestamp": np.arange(0, 10, 1),
        "Gas [Units]": np.sin(np.arange(0, 10, 1)),
        "Water [Units]": np.cos(np.arange(0, 10, 1)),
    }
    phase_data = pd.DataFrame(data)

    # Compute descriptive statistics
    stats = compute_descriptive_statistics(phase_data)

    # Assert that the function returns a dictionary
    assert isinstance(stats, dict)

    # Assert that the keys of the dictionary are the phase names
    assert set(stats.keys()) == {"gas", "water"}

    # Assert that the values of the dictionary are dictionaries
    for phase in stats.values():
        assert isinstance(phase, dict)

        # Assert that the dictionary contains the expected keys
        expected_keys = {
            "count",
            "mean",
            "median",
            "std",
            "min",
            "max",
            "percentile_25",
            "percentile_50",
            "percentile_75",
            "kurtosis",
            "skewness",
        }
        assert set(phase.keys()) == expected_keys

        # Assert that the values are of the correct type (float or int)
        for value in phase.values():
            assert isinstance(value, (float, int))


def test_compute_descriptive_statistics_empty_dataframe():
    """
    Tests the compute_descriptive_statistics function with an empty DataFrame.
    """
    phase_data = pd.DataFrame()
    with pytest.raises(ValueError, match="Phase data is empty. Cannot compute statistics."):
        compute_descriptive_statistics(phase_data)


def test_compute_descriptive_statistics_single_phase():
    """
    Tests the compute_descriptive_statistics function with a DataFrame containing only one phase.
    """
    # Create a DataFrame with a single phase
    data = {
        "Timestamp": np.arange(0, 10, 1),
        "Gas [Units]": np.sin(np.arange(0, 10, 1)),
    }
    phase_data = pd.DataFrame(data)

    # Compute descriptive statistics
    stats = compute_descriptive_statistics(phase_data)

    # Assert that the function returns a dictionary
    assert isinstance(stats, dict)

    # Assert that the dictionary contains the statistics for the single phase
    assert "gas" in stats
    assert isinstance(stats["gas"], dict)


def test_compute_descriptive_statistics_no_timestamp():
    """
    Tests the compute_descriptive_statistics function with a DataFrame that does not contain a
    timestamp column.
    """
    data = {
        "Gas [Units]": np.sin(np.arange(0, 10, 1)),
        "Water Oil [Units]": np.cos(np.arange(0, 10, 1)),
    }
    phase_data = pd.DataFrame(data)

    # Compute descriptive statistics
    stats = compute_descriptive_statistics(phase_data)

    # Assert that the function returns a dictionary
    assert isinstance(stats, dict)

    # Assert that the dictionary contains the statistics for both phases
    assert "gas" in stats
    assert "water_oil" in stats
    assert isinstance(stats["gas"], dict)
    assert isinstance(stats["water_oil"], dict)
