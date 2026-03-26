"""Tests for well_filtering module."""

import polars as pl

from flowanalyzer.autocalibration.core.well_filtering import filter_for_wells


def test_filter_for_wells_basic():
    """
    Test filter_for_wells with basic data that should pass all filters.
    """
    # Create mock reference data with segments that meet criteria
    reference_data = {
        "oil": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "flowrate": [100, 105, 95, 200, 210, 190, 150, 155, 145],
                "unix_timestamp": [0, 60, 120, 180, 240, 300, 360, 420, 480],
            }
        ),
        "water": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "flowrate": [50, 55, 45, 80, 85, 75, 60, 65, 55],
                "unix_timestamp": [0, 60, 120, 180, 240, 300, 360, 420, 480],
            }
        ),
    }

    min_flowrate_per_phase = {"oil": 90, "water": 40}
    max_flowrate_per_phase = {"oil": 220, "water": 90}

    result = filter_for_wells(reference_data, min_flowrate_per_phase, max_flowrate_per_phase)

    # All segments should pass
    assert "oil" in result
    assert "water" in result
    assert len(result["oil"]) == 9
    assert len(result["water"]) == 9
    assert list(result["oil"]["segment"].unique()) == [1, 2, 3]
    assert list(result["water"]["segment"].unique()) == [1, 2, 3]


def test_filter_for_wells_filters_low_flow():
    """
    Test that segments with mean flowrate below minimum are filtered out.
    """
    reference_data = {
        "oil": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2],
                "flowrate": [100, 105, 95, 20, 25, 15],  # Segment 2 too low
                "unix_timestamp": [0, 60, 120, 180, 240, 300],
            }
        ),
        "water": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2],
                "flowrate": [50, 55, 45, 60, 65, 55],
                "unix_timestamp": [0, 60, 120, 180, 240, 300],
            }
        ),
    }

    min_flowrate_per_phase = {"oil": 50, "water": 40}
    max_flowrate_per_phase = {"oil": 200, "water": 100}

    result = filter_for_wells(reference_data, min_flowrate_per_phase, max_flowrate_per_phase)

    # Only segment 1 should remain (segment 2 oil flow too low)
    assert len(result["oil"]) == 3
    assert len(result["water"]) == 3
    assert list(result["oil"]["segment"].unique()) == [1]
    assert list(result["water"]["segment"].unique()) == [1]


def test_filter_for_wells_filters_high_flow():
    """
    Test that segments with mean flowrate above maximum are filtered out.
    """
    reference_data = {
        "oil": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2],
                "flowrate": [100, 105, 95, 300, 310, 290],  # Segment 2 too high
                "unix_timestamp": [0, 60, 120, 180, 240, 300],
            }
        ),
        "water": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2],
                "flowrate": [50, 55, 45, 60, 65, 55],
                "unix_timestamp": [0, 60, 120, 180, 240, 300],
            }
        ),
    }

    min_flowrate_per_phase = {"oil": 50, "water": 40}
    max_flowrate_per_phase = {"oil": 200, "water": 100}

    result = filter_for_wells(reference_data, min_flowrate_per_phase, max_flowrate_per_phase)

    # Only segment 1 should remain (segment 2 oil flow too high)
    assert len(result["oil"]) == 3
    assert len(result["water"]) == 3
    assert list(result["oil"]["segment"].unique()) == [1]
    assert list(result["water"]["segment"].unique()) == [1]


def test_filter_for_wells_multiple_phases_intersection():
    """
    Test that only segments valid for ALL phases are kept.
    """
    reference_data = {
        "oil": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "flowrate": [100, 105, 95, 150, 155, 145, 180, 185, 175],
                "unix_timestamp": [0, 60, 120, 180, 240, 300, 360, 420, 480],
            }
        ),
        "water": pl.DataFrame(
            {
                "segment": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "flowrate": [50, 55, 45, 30, 35, 25, 60, 65, 55],  # Segment 2 too low
                "unix_timestamp": [0, 60, 120, 180, 240, 300, 360, 420, 480],
            }
        ),
    }

    min_flowrate_per_phase = {"oil": 90, "water": 40}
    max_flowrate_per_phase = {"oil": 200, "water": 100}

    result = filter_for_wells(reference_data, min_flowrate_per_phase, max_flowrate_per_phase)

    # Only segments 1 and 3 should remain (segment 2 water flow too low)
    assert len(result["oil"]) == 6
    assert len(result["water"]) == 6
    assert sorted(result["oil"]["segment"].unique()) == [1, 3]
    assert sorted(result["water"]["segment"].unique()) == [1, 3]


def test_filter_for_wells_empty_result():
    """
    Test scenario where no segments meet the criteria.
    """
    reference_data = {
        "oil": pl.DataFrame(
            {
                "segment": [1, 1, 1],
                "flowrate": [10, 15, 5],  # Too low
                "unix_timestamp": [0, 60, 120],
            }
        ),
        "water": pl.DataFrame(
            {
                "segment": [1, 1, 1],
                "flowrate": [5, 8, 3],  # Too low
                "unix_timestamp": [0, 60, 120],
            }
        ),
    }

    min_flowrate_per_phase = {"oil": 50, "water": 40}
    max_flowrate_per_phase = {"oil": 200, "water": 100}

    result = filter_for_wells(reference_data, min_flowrate_per_phase, max_flowrate_per_phase)

    # No segments should remain
    assert len(result["oil"]) == 0
    assert len(result["water"]) == 0
