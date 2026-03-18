"""Tests for evaluation module."""

import datetime

import numpy as np

from flowanalyzer.autocalibration.core.evaluation import (
    baseline_estimation,
    calculate_evaluation_metrics,
    get_datetime_array,
)
from flowanalyzer.data.flow.flowdata import FlowData


def test_baseline_estimation_single_phase():
    """
    Test baseline_estimation with single phase data.
    """
    flowdata_references = {
        "oil": [
            FlowData(phase_name="oil", timestamp=0, flowrate=100),
            FlowData(phase_name="oil", timestamp=60, flowrate=110),
            FlowData(phase_name="oil", timestamp=120, flowrate=90),
        ]
    }

    result = baseline_estimation(flowdata_references)

    assert "oil" in result
    assert result["oil"] == 100  # Mean of 100, 110, 90


def test_baseline_estimation_multiple_phases():
    """
    Test baseline_estimation with multiple phases.
    """
    flowdata_references = {
        "oil": [
            FlowData(phase_name="oil", timestamp=0, flowrate=100),
            FlowData(phase_name="oil", timestamp=60, flowrate=100),
        ],
        "water": [
            FlowData(phase_name="water", timestamp=0, flowrate=50),
            FlowData(phase_name="water", timestamp=60, flowrate=60),
            FlowData(phase_name="water", timestamp=120, flowrate=40),
        ],
    }

    result = baseline_estimation(flowdata_references)

    assert "oil" in result
    assert "water" in result
    assert result["oil"] == 100  # Mean of 100, 100
    assert result["water"] == 50  # Mean of 50, 60, 40


def test_baseline_estimation_empty_data():
    """
    Test baseline_estimation with empty phase data.
    """
    flowdata_references = {"oil": []}

    result = baseline_estimation(flowdata_references)

    assert "oil" in result
    assert np.isnan(result["oil"])  # Mean of empty array


def test_calculate_evaluation_metrics_basic():
    """
    Test calculate_evaluation_metrics with basic data.
    """
    estimated_flowrates = {"oil": np.array([100, 110, 90, 105])}
    references_flowrates = {"oil": np.array([100, 100, 100, 100])}

    result = calculate_evaluation_metrics(estimated_flowrates, references_flowrates)

    assert "oil" in result
    assert "rms" in result["oil"]
    assert "mae" in result["oil"]
    assert "rel_mae" in result["oil"]
    assert "correlation" in result["oil"]
    assert "p_value" in result["oil"]

    # Check RMS calculation: sqrt(mean((errors)^2))
    expected_rms = np.sqrt(np.mean([0, 100, 100, 25]))
    assert np.isclose(result["oil"]["rms"], expected_rms)

    # Check MAE calculation
    expected_mae = np.mean([0, 10, 10, 5])
    assert np.isclose(result["oil"]["mae"], expected_mae)


def test_calculate_evaluation_metrics_perfect_estimation():
    """
    Test calculate_evaluation_metrics with perfect estimation.
    """
    estimated_flowrates = {"oil": np.array([100, 110, 90, 105])}
    references_flowrates = {"oil": np.array([100, 110, 90, 105])}

    result = calculate_evaluation_metrics(estimated_flowrates, references_flowrates)

    assert result["oil"]["rms"] == 0.0
    assert result["oil"]["mae"] == 0.0
    assert result["oil"]["rel_mae"] == 0.0
    assert result["oil"]["correlation"] == 1.0


def test_calculate_evaluation_metrics_with_baseline():
    """
    Test calculate_evaluation_metrics with baseline comparison.
    """
    estimated_flowrates = {"oil": np.array([100, 110, 90, 105])}
    references_flowrates = {"oil": np.array([95, 105, 85, 100])}
    baseline = {"oil": 200.0}  # Poor baseline

    result = calculate_evaluation_metrics(
        estimated_flowrates, references_flowrates, baseline_estimation=baseline
    )

    assert "improvement_vs_baseline" in result["oil"]
    # Baseline MAE should be much larger than model MAE
    assert result["oil"]["improvement_vs_baseline"] > 0


def test_calculate_evaluation_metrics_multiple_phases():
    """
    Test calculate_evaluation_metrics with multiple phases.
    """
    estimated_flowrates = {
        "oil": np.array([100, 110, 90]),
        "water": np.array([50, 55, 45]),
    }
    references_flowrates = {
        "oil": np.array([100, 100, 100]),
        "water": np.array([50, 50, 50]),
    }

    result = calculate_evaluation_metrics(estimated_flowrates, references_flowrates)

    assert "oil" in result
    assert "water" in result
    assert "rms" in result["oil"]
    assert "rms" in result["water"]


def test_calculate_evaluation_metrics_single_value():
    """
    Test calculate_evaluation_metrics with single value (should return NaN).
    """
    estimated_flowrates = {"oil": np.array([100])}
    references_flowrates = {"oil": np.array([100])}

    result = calculate_evaluation_metrics(estimated_flowrates, references_flowrates)

    assert "oil" in result
    assert np.isnan(result["oil"]["rms"])
    assert np.isnan(result["oil"]["correlation"])


def test_calculate_evaluation_metrics_negative_correlation():
    """
    Test calculate_evaluation_metrics with negatively correlated data.
    """
    estimated_flowrates = {"oil": np.array([100, 90, 80, 70, 60])}
    references_flowrates = {"oil": np.array([60, 70, 80, 90, 100])}

    result = calculate_evaluation_metrics(estimated_flowrates, references_flowrates)

    assert result["oil"]["correlation"] < 0  # Negative correlation expected


def test_get_datetime_array_basic():
    """
    Test get_datetime_array with basic timestamps.
    """
    timestamps = np.array([0, 3600, 7200])  # 0, 1h, 2h

    result = get_datetime_array(timestamps)

    assert len(result) == 3
    assert isinstance(result[0], datetime.datetime)
    assert result[0].tzinfo == datetime.UTC
    assert result[0].second == 0  # Seconds should be zeroed
    assert result[0].microsecond == 0  # Microseconds should be zeroed


def test_get_datetime_array_timezone():
    """
    Test that get_datetime_array returns UTC timezone.
    """
    timestamps = np.array([1609459200])  # 2021-01-01 00:00:00 UTC

    result = get_datetime_array(timestamps)

    assert result[0].tzinfo == datetime.UTC
    assert result[0].year == 2021
    assert result[0].month == 1
    assert result[0].day == 1


def test_get_datetime_array_seconds_and_microseconds_zeroed():
    """
    Test that seconds and microseconds are zeroed.
    """
    # Timestamp with seconds and microseconds
    timestamps = np.array([1609459245])  # 2021-01-01 00:00:45 UTC

    result = get_datetime_array(timestamps)

    assert result[0].second == 0
    assert result[0].microsecond == 0
    assert result[0].minute == 0


def test_get_datetime_array_multiple_timestamps():
    """
    Test get_datetime_array with multiple timestamps.
    """
    timestamps = np.array([0, 86400, 172800])  # 0, 1 day, 2 days

    result = get_datetime_array(timestamps)

    assert len(result) == 3
    assert (result[1] - result[0]).days == 1
    assert (result[2] - result[0]).days == 2


def test_get_datetime_array_empty():
    """
    Test get_datetime_array with empty array.
    """
    timestamps = np.array([])

    result = get_datetime_array(timestamps)

    assert len(result) == 0
