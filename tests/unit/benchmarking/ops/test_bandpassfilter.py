"""Test cases for the normalize_errors function in the bandpassfilter module."""

import numpy as np
import pandas as pd
import pytest

from flowanalyzer.benchmarking.configs import FrequencyAnalysisConfig
from flowanalyzer.benchmarking.ops.bandpassfilter import analyze_frequency, normalize_errors


@pytest.fixture
def mock_data():
    """
    Creates mock data for testing the analyze_frequency function.
    """
    np.random.seed(42)  # For reproducibility
    # Create a time series with some data
    time = np.arange(0, 100, 1)
    # Create two dataframes with two phases
    ground_truths = pd.DataFrame(
        {"Timestamp": time, "Phase1": np.sin(time), "Phase2": np.cos(time)}
    )
    predictions = pd.DataFrame(
        {
            "Timestamp": time,
            "Phase1": np.sin(time) + 0.1 * np.random.randn(len(time)),
            "Phase2": np.cos(time) + 0.1 * np.random.randn(len(time)),
        }
    )
    return ground_truths, predictions


def test_analyze_frequency(mock_data):
    """
    Tests the analyze_frequency function with mock data.
    """
    ground_truths, predictions = mock_data
    config = FrequencyAnalysisConfig()
    results = analyze_frequency(
        config_obj=config, ground_truths=ground_truths, predictions=predictions
    )

    # Assert that the results are a dictionary
    assert isinstance(results, dict)

    # Assert that the keys of the results are the same as the columns of the predictions
    assert set(results.keys()) == set(predictions.columns) - {"Timestamp"}

    # Assert that the values of the results are dictionaries
    for phase in results.values():
        assert isinstance(phase, dict)
        assert "stats" in phase
        assert "pvalues" in phase
        assert "rms_errors" in phase
        assert "mean_errors" in phase
        assert "max_errors" in phase

        # Assert that the keys of the stats, pvalues, rms_errors, mean_errors, and
        # max_errors are the same
        intervals = [
            "10_seconds-minute",
            "minute-hour",
            "hour-day",
            "day-week",
            "week-month",
            "month-quarter",
        ]
        assert set(phase["stats"].keys()) == set(intervals)
        assert set(phase["pvalues"].keys()) == set(intervals)
        assert set(phase["rms_errors"].keys()) == set(intervals)
        assert set(phase["mean_errors"].keys()) == set(intervals)
        assert set(phase["max_errors"].keys()) == set(intervals)

        # Assert that the values of the stats, pvalues, rms_errors, mean_errors, and
        # max_errors are floats
        for key in phase["stats"].keys():
            assert isinstance(phase["stats"][key], float)
            assert isinstance(phase["pvalues"][key], float)
            assert isinstance(phase["rms_errors"][key], float)
            assert isinstance(phase["mean_errors"][key], float)
            assert isinstance(phase["max_errors"][key], float)


def test_analyze_frequency_empty_data():
    """
    Tests the analyze_frequency function with empty data.
    """
    ground_truths = pd.DataFrame({"Timestamp": [], "Phase1": [], "Phase2": []})
    predictions = pd.DataFrame({"Timestamp": [], "Phase1": [], "Phase2": []})
    config = FrequencyAnalysisConfig()
    with pytest.raises(ValueError):
        analyze_frequency(config_obj=config, ground_truths=ground_truths, predictions=predictions)


def test_analyze_frequency_calculations(mock_data):
    """
    Tests if the calculations in the analyze_frequency function are correct using mock data.
    """
    ground_truths, predictions = mock_data
    config = FrequencyAnalysisConfig()

    # Define expected values for the test
    expected_values = {
        predictions.columns[1]: {
            "10_seconds-minute": {
                "expected_stats": 0.9892535946112748,
                "expected_pvalues": 1.1954512597951092e-83,
                "expected_rms_errors": 0.046378119872696785,
                "expected_mean_errors": 0.03717342627256292,
                "expected_max_errors": 0.13118977773826934,
            },
            "minute-hour": {
                "expected_stats": 0.9735085312025071,
                "expected_pvalues": 1.3048103490337603e-64,
                "expected_rms_errors": 0.06884151980296867,
                "expected_mean_errors": 0.0514675690351559,
                "expected_max_errors": 0.12526019885960715,
            },
            "hour-day": {
                "expected_stats": -0.9999889938430022,
                "expected_pvalues": 4.962790994374294e-230,
                "expected_rms_errors": -3.776747263936823,
                "expected_mean_errors": -3.7772226484944618,
                "expected_max_errors": -3.839859143175464,
            },
            "day-week": {
                "expected_stats": -0.9999999909570728,
                "expected_pvalues": 0.0,
                "expected_rms_errors": -3.8162687440115377,
                "expected_mean_errors": -3.8162643703039603,
                "expected_max_errors": -3.826159321680756,
            },
            "week-month": {
                "expected_stats": -0.9999999997039045,
                "expected_pvalues": 0.0,
                "expected_rms_errors": -3.787511338255501,
                "expected_mean_errors": -3.787511270848899,
                "expected_max_errors": -3.7887364168392677,
            },
            "month-quarter": {
                "expected_stats": -0.9999999991973355,
                "expected_pvalues": 0.0,
                "expected_rms_errors": -3.7844415633519675,
                "expected_mean_errors": -3.784441559361531,
                "expected_max_errors": -3.784739545286581,
            },
        },
        predictions.columns[2]: {
            "10_seconds-minute": {
                "expected_stats": 0.9873043694338367,
                "expected_pvalues": 4.024113969738642e-80,
                "expected_rms_errors": 0.0808121705188845,
                "expected_mean_errors": 0.06129721115590034,
                "expected_max_errors": 0.2302483130089593,
            },
            "minute-hour": {
                "expected_stats": 0.9962200552300714,
                "expected_pvalues": 8.200312866057485e-106,
                "expected_rms_errors": 0.22181118533761082,
                "expected_mean_errors": 0.20593250195297216,
                "expected_max_errors": 0.2985202199559167,
            },
            "hour-day": {
                "expected_stats": 0.9996296841764739,
                "expected_pvalues": 3.2504776773799708e-155,
                "expected_rms_errors": 0.20775599201378828,
                "expected_mean_errors": 0.20772353595944498,
                "expected_max_errors": 0.21360581933894404,
            },
            "day-week": {
                "expected_stats": 0.9999999866486808,
                "expected_pvalues": 0.0,
                "expected_rms_errors": 0.21899775932893767,
                "expected_mean_errors": 0.21899750499954046,
                "expected_max_errors": 0.21956854507173787,
            },
            "week-month": {
                "expected_stats": 0.9999999997369193,
                "expected_pvalues": 0.0,
                "expected_rms_errors": 0.21988971581889416,
                "expected_mean_errors": 0.21988971191787318,
                "expected_max_errors": 0.2199607402014744,
            },
            "month-quarter": {
                "expected_stats": 0.9999999999656937,
                "expected_pvalues": 0.0,
                "expected_rms_errors": 0.21998491595307246,
                "expected_mean_errors": 0.2199849157215579,
                "expected_max_errors": 0.22000222262875735,
            },
        },
    }

    results = analyze_frequency(
        config_obj=config, ground_truths=ground_truths, predictions=predictions
    )

    # Iterate over the results and assert that the values are as expected
    for phase_name, phase_data in results.items():
        for interval in phase_data["stats"].keys():
            if not np.isclose(
                phase_data["stats"][interval],
                expected_values[phase_name][interval]["expected_stats"],
                rtol=0.001,
            ):
                print(
                    f"Phase: {phase_name}, Interval: {interval}, "
                    f"Expected: {expected_values[phase_name][interval]['expected_stats']}, "
                    f"Got: {phase_data['stats'][interval]}"
                )
                assert False
            if not np.isclose(
                phase_data["pvalues"][interval],
                expected_values[phase_name][interval]["expected_pvalues"],
                rtol=0.001,
            ):
                print(
                    f"Phase: {phase_name}, Interval: {interval}, "
                    f"Expected: {expected_values[phase_name][interval]['expected_pvalues']}, "
                    f"Got: {phase_data['pvalues'][interval]}"
                )
                assert False
            if not np.isclose(
                phase_data["rms_errors"][interval],
                expected_values[phase_name][interval]["expected_rms_errors"],
                rtol=0.001,
            ):
                print(
                    f"Phase: {phase_name}, Interval: {interval}, "
                    f"Expected: {expected_values[phase_name][interval]['expected_rms_errors']}, "
                    f"Got: {phase_data['rms_errors'][interval]}"
                )
                assert False
            if not np.isclose(
                phase_data["mean_errors"][interval],
                expected_values[phase_name][interval]["expected_mean_errors"],
                rtol=0.001,
            ):
                print(
                    f"Phase: {phase_name}, Interval: {interval}, "
                    f"Expected: {expected_values[phase_name][interval]['expected_mean_errors']}, "
                    f"Got: {phase_data['mean_errors'][interval]}"
                )
                assert False
            if not np.isclose(
                phase_data["max_errors"][interval],
                expected_values[phase_name][interval]["expected_max_errors"],
                rtol=0.001,
            ):
                print(
                    f"Phase: {phase_name}, Interval: {interval}, "
                    f"Expected: {expected_values[phase_name][interval]['expected_max_errors']}, "
                    f"Got: {phase_data['max_errors'][interval]}"
                )
                assert False


@pytest.mark.parametrize(
    "ground_truth_filtered, prediction_filtered, expected_rms_error, expected_mean_error, "
    "expected_max_error",
    [
        (np.array([1, 2, 3]), np.array([1, 2, 3]), 0.0, 0.0, 0.0),  # Identical arrays
        (np.array([1, 2, 3]), np.array([4, 5, 6]), 0.5042, 0.5042, 0.5042),  # Different arrays
        (np.array([0, 0, 0]), np.array([0, 0, 0]), np.nan, np.nan, np.nan),  # Zero arrays
        (np.array([1, 1, 1]), np.array([2, 2, 2]), 0.6666, 0.6666, 0.6666),
        # Constant arrays with a difference
        (np.array([-1, 0, 1]), np.array([1, 0, -1]), 0.6666, 0.5443, 0.81649),  # Negative values
    ],
)
def test_normalize_errors(
    ground_truth_filtered,
    prediction_filtered,
    expected_rms_error,
    expected_mean_error,
    expected_max_error,
):
    """
    Test the normalize_errors function with various scenarios.
    """
    rms_error, mean_error, max_error = normalize_errors(ground_truth_filtered, prediction_filtered)

    if np.isnan(expected_rms_error):
        assert np.isnan(rms_error)
        assert np.isnan(mean_error)
        assert np.isnan(max_error)
    else:
        assert np.isclose(rms_error, expected_rms_error, rtol=0.0001)
        assert np.isclose(mean_error, expected_mean_error, rtol=0.0001)
        assert np.isclose(max_error, expected_max_error, rtol=0.0001)
