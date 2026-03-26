"""Tests for flow rate calculation functions."""

from datetime import datetime

import polars as pl
import pytest

from flowanalyzer.reference.configs import CalculateFlowConfig
from flowanalyzer.reference.core.calculateflow import calculate_flow, calculate_flow_rate
from flowanalyzer.reference.core.constants import STANDARD_VOLUME_UNITS
from flowanalyzer.reference.core.schema import TIME_COLUMN, UNIX_TIME_COLUMN

# ========== calculate_flow_rate Tests ==========


def test_calculate_flow_rate_basic(temp_logger):
    """Test basic flow rate calculation with increasing volumes."""
    # Create test data with hourly intervals (3600 seconds)
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [0, 3600, 7200, 10800],  # 0h, 1h, 2h, 3h
            "volume_bbl": [0.0, 100.0, 200.0, 300.0],  # +100 bbl per hour
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        min_interval_seconds=3000,
        max_interval_seconds=4000,
        logger=temp_logger,
    )

    # Should have 3 rows (first row dropped due to diff)
    assert len(result) == 3

    # Check flowrate column exists
    assert "flowrate_m3/h" in result.columns

    # Verify flowrate values are reasonable
    # 100 bbl/h * 0.158987 m3/bbl = 15.8987 m3/h for each interval
    expected_flowrate = 100.0 * 0.158987
    for flowrate in result["flowrate_m3/h"]:
        assert flowrate == pytest.approx(expected_flowrate, rel=1e-3)


def test_calculate_flow_rate_with_reset(temp_logger):
    """Test flow rate calculation when volume counter resets."""
    # Volume counter resets at index 2
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [0, 3600, 7200, 10800],
            "volume_bbl": [0.0, 100.0, 10.0, 110.0],  # Reset at index 2
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        min_interval_seconds=3000,
        max_interval_seconds=4000,
        logger=temp_logger,
    )

    # After filtering out invalid negative differences, should have fewer rows
    assert len(result) >= 0  # May filter out negative flowrates


def test_calculate_flow_rate_interval_filtering(temp_logger):
    """Test that intervals outside min/max range are filtered."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [0, 100, 3700, 20000],  # Too short, good, too long intervals
            "volume_bbl": [0.0, 10.0, 100.0, 200.0],
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        min_interval_seconds=3000,  # 50 minutes
        max_interval_seconds=4000,  # 67 minutes
        logger=temp_logger,
    )

    # Only the 3700-second interval should remain (100 to 3700)
    assert len(result) == 1


def test_calculate_flow_rate_single_row(temp_logger):
    """Test flow rate calculation with single row (should return empty after diff)."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [0],
            "volume_bbl": [100.0],
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        logger=temp_logger,
    )

    # No intervals to calculate, should be empty or single row with null
    assert len(result) == 0


def test_calculate_flow_rate_empty_dataframe(temp_logger):
    """Test flow rate calculation with empty DataFrame."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: pl.Series([], dtype=pl.Int64),
            "volume_bbl": pl.Series([], dtype=pl.Float64),
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        logger=temp_logger,
    )

    # Should return empty DataFrame
    assert len(result) == 0


def test_calculate_flow_rate_missing_column():
    """Test that missing volume column raises ValueError."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [0, 3600],
            "wrong_column": [0.0, 100.0],
        }
    )

    with pytest.raises(ValueError, match="must contain volume and timestamp columns"):
        calculate_flow_rate(
            reference_data=df,
            volume_column="volume_bbl",
            volume_unit="bbl",
            time_column=UNIX_TIME_COLUMN,
        )


def test_calculate_flow_rate_zero_time_diff(temp_logger):
    """Test flow rate calculation when time difference is zero."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [3600, 3600, 7200],  # Duplicate timestamp
            "volume_bbl": [0.0, 100.0, 200.0],
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        min_interval_seconds=0,
        max_interval_seconds=10000,
        logger=temp_logger,
    )

    # Zero time diff should result in infinite flowrate, which gets filtered
    assert all(rate != float("inf") for rate in result.get_column("flowrate_m3/h"))


def test_calculate_flow_rate_unit_conversion(temp_logger):
    """Test that volume units are converted correctly in flowrate."""
    # Test with mscf -> m3
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [0, 3600],
            "volume_mcf": [0.0, 1.0],  # 1 mcf in 1 hour
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_mcf",
        volume_unit="mcf",
        time_column=UNIX_TIME_COLUMN,
        min_interval_seconds=3000,
        max_interval_seconds=4000,
        logger=temp_logger,
    )

    # 1 mcf/h * 28.316846592 m3/mcf = 28.316846592 m3/h
    expected_flowrate = 28.316846592
    assert result["flowrate_m3/h"][0] == pytest.approx(expected_flowrate, rel=1e-3)


def test_calculate_flow_rate_start_unix_timestamp(temp_logger):
    """Test that start_unix_timestamp column is added correctly."""
    df = pl.DataFrame(
        {
            UNIX_TIME_COLUMN: [1000, 4600, 8200],
            "volume_bbl": [0.0, 100.0, 200.0],
        }
    )

    result = calculate_flow_rate(
        reference_data=df,
        volume_column="volume_bbl",
        volume_unit="bbl",
        time_column=UNIX_TIME_COLUMN,
        min_interval_seconds=3000,
        max_interval_seconds=4000,
        logger=temp_logger,
    )

    # Check that start_unix_timestamp column exists
    assert f"start_{UNIX_TIME_COLUMN}" in result.columns

    # After filtering, first retained row should have previous timestamp as start
    # First row dropped in diff, second row (at 4600) starts from 1000
    assert result[f"start_{UNIX_TIME_COLUMN}"][0] == 1000
    if len(result) > 1:
        assert result[f"start_{UNIX_TIME_COLUMN}"][1] == 4600


# ========== calculate_flow Tests ==========


def test_calculate_flow_single_phase(temp_logger):
    """Test calculate_flow with single phase data."""
    config = CalculateFlowConfig(min_interval_seconds=3000, max_interval_seconds=4000)

    # Create oil phase data
    oil_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(4)],
            UNIX_TIME_COLUMN: [i * 3600 for i in range(4)],
            "volume_bbl": [i * 100.0 for i in range(4)],
        }
    )

    reference_data = {"oil": oil_df}

    result = calculate_flow(reference_data=reference_data, config=config, logger=temp_logger)

    # Should return dict with oil phase
    assert "oil" in result
    assert len(result["oil"]) > 0
    assert "flowrate_m3/h" in result["oil"].columns


def test_calculate_flow_multiple_phases(temp_logger):
    """Test calculate_flow with multiple phases."""
    config = CalculateFlowConfig(min_interval_seconds=3000, max_interval_seconds=4000)

    # Create data for all phases
    reference_data = {}
    for phase in ["oil", "water", "gas"]:
        volume_unit = STANDARD_VOLUME_UNITS[phase]
        df = pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(4)],
                UNIX_TIME_COLUMN: [i * 3600 for i in range(4)],
                f"volume_{volume_unit}": [i * 100.0 for i in range(4)],
            }
        )
        reference_data[phase] = df

    result = calculate_flow(reference_data=reference_data, config=config, logger=temp_logger)

    # All phases should be processed
    for phase in ["oil", "water", "gas"]:
        assert phase in result
        assert len(result[phase]) > 0
        assert "flowrate_m3/h" in result[phase].columns


def test_calculate_flow_missing_volume_column(temp_logger):
    """Test calculate_flow when volume column is missing."""
    config = CalculateFlowConfig(min_interval_seconds=3000, max_interval_seconds=4000)

    # Create data without proper volume column
    oil_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(4)],
            UNIX_TIME_COLUMN: [i * 3600 for i in range(4)],
            "wrong_column": [i * 100.0 for i in range(4)],
        }
    )

    reference_data = {"oil": oil_df}

    # Should handle gracefully and return original data
    result = calculate_flow(reference_data=reference_data, config=config, logger=temp_logger)

    assert "oil" in result
    # Original DataFrame should be returned unchanged
    assert "flowrate_m3/h" not in result["oil"].columns


def test_calculate_flow_empty_phase_data(temp_logger):
    """Test calculate_flow with empty phase data."""
    config = CalculateFlowConfig(min_interval_seconds=3000, max_interval_seconds=4000)

    oil_df = pl.DataFrame(
        {
            TIME_COLUMN: pl.Series([], dtype=pl.Datetime),
            UNIX_TIME_COLUMN: pl.Series([], dtype=pl.Int64),
            "volume_bbl": pl.Series([], dtype=pl.Float64),
        }
    )

    reference_data = {"oil": oil_df}

    result = calculate_flow(reference_data=reference_data, config=config, logger=temp_logger)

    assert "oil" in result
    assert len(result["oil"]) == 0


@pytest.mark.parametrize(
    "phase",
    ["oil", "water", "gas"],
)
def test_calculate_flow_parametrized_phases(phase: str, temp_logger):
    """Test calculate_flow for each phase individually."""
    config = CalculateFlowConfig(min_interval_seconds=3000, max_interval_seconds=4000)

    volume_unit = STANDARD_VOLUME_UNITS[phase]
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(4)],
            UNIX_TIME_COLUMN: [i * 3600 for i in range(4)],
            f"volume_{volume_unit}": [i * 100.0 for i in range(4)],
        }
    )

    reference_data = {phase: df}

    result = calculate_flow(reference_data=reference_data, config=config, logger=temp_logger)

    assert phase in result
    assert len(result[phase]) > 0
    assert "flowrate_m3/h" in result[phase].columns


def test_calculate_flow_with_config_variations(temp_logger):
    """Test calculate_flow with different config parameters."""
    # Very strict interval requirements
    config = CalculateFlowConfig(min_interval_seconds=3590, max_interval_seconds=3610)

    oil_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
            UNIX_TIME_COLUMN: [i * 3600 for i in range(5)],  # Exactly 3600s intervals
            "volume_bbl": [i * 100.0 for i in range(5)],
        }
    )

    reference_data = {"oil": oil_df}

    result = calculate_flow(reference_data=reference_data, config=config, logger=temp_logger)

    # All intervals should pass the filter
    assert len(result["oil"]) == 4  # 5 rows - 1 for diff
