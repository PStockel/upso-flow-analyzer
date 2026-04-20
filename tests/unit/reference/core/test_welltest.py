"""Tests for flowanalyzer.reference.core.welltest module.

Tests well test calculation functions including interval extraction and production aggregation.
"""

from datetime import datetime

import polars as pl

from flowanalyzer.reference.core.constants import STANDARD_VOLUME_UNITS
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.schema import (
    PRODUCTION_COLUMNS,
    SEPARATOR_NAME_COLUMN,
    TIME_COLUMN,
    UNIX_TIME_COLUMN,
    WELL_NAME_COLUMN,
    WELLTEST_START_TIME_COLUMN,
    WELLTEST_STOP_TIME_COLUMN,
)
from flowanalyzer.reference.core.welltest import (
    _get_welltest_intervals_for_single_line,
    _get_welltest_intervals_from_scheduling,
    _get_welltest_production_for_intervals,
    calculate_welltest,
)


def test_get_welltest_intervals_for_spidervalve_basic():
    """Test basic spidervalve interval extraction."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(10)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(10)],
            "spider_valve": [0, 0, 1, 1, 1, 0, 0, 1, 1, 0],
        }
    )

    result = _get_welltest_intervals_from_scheduling(
        dataframe=df,
        well_name="Well1",
        separator_name="Sep1",
        scheduling_column="spider_valve",
    )

    # Should detect 2 intervals: indices 2-5 and 7-9
    assert len(result) == 2
    assert WELLTEST_START_TIME_COLUMN in result.columns
    assert WELLTEST_STOP_TIME_COLUMN in result.columns
    assert WELL_NAME_COLUMN in result.columns


def test_get_welltest_intervals_from_scheduling_no_transitions():
    """Test spidervalve with no transitions (all zeros or all ones)."""
    # All zeros - no well test
    df_zeros = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
            "spider_valve": [0, 0, 0, 0, 0],
        }
    )

    result = _get_welltest_intervals_from_scheduling(
        dataframe=df_zeros,
        well_name="Well1",
        separator_name="Sep1",
        scheduling_column="spider_valve",
    )

    # No intervals detected
    assert len(result) == 0


def test_get_welltest_intervals_from_scheduling_missing_column():
    """Test spidervalve interval extraction with missing scheduling column."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
        }
    )

    result = _get_welltest_intervals_from_scheduling(
        dataframe=df,
        well_name="Well1",
        separator_name="Sep1",
        scheduling_column="missing_column",
    )

    # Should return empty DataFrame
    assert len(result) == 0


def test_get_welltest_intervals_for_spidervalve_with_nulls():
    """Test spidervalve interval extraction with null values."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(10)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(10)],
            "spider_valve": [0, None, 1, 1, None, 0, 0, 1, 1, 0],
        }
    )

    result = _get_welltest_intervals_from_scheduling(
        dataframe=df,
        well_name="Well1",
        separator_name="Sep1",
        scheduling_column="spider_valve",
    )

    # Should drop nulls and detect intervals
    assert len(result) >= 1
    assert WELL_NAME_COLUMN in result.columns


def test_get_welltest_intervals_for_single_line_basic():
    """Test single line interval extraction."""
    df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
        }
    )

    result = _get_welltest_intervals_for_single_line(
        dataframe=df, well_name="Well1", separator_name="Sep1"
    )

    # Should create one interval from first to last timestamp
    assert len(result) == 1
    assert result[WELLTEST_START_TIME_COLUMN][0] == datetime(2025, 1, 1, 0)
    assert result[WELLTEST_STOP_TIME_COLUMN][0] == datetime(2025, 1, 1, 4)
    assert result[WELL_NAME_COLUMN][0] == "Well1"
    assert result[SEPARATOR_NAME_COLUMN][0] == "Sep1"
    # Note: Implementation doesn't add unix timestamps for single line


def test_get_welltest_production_for_intervals_basic():
    """Test production calculation for well test intervals."""
    # Create well test intervals
    welltest_df = pl.DataFrame(
        {
            WELLTEST_START_TIME_COLUMN: [datetime(2025, 1, 1, 0), datetime(2025, 1, 1, 5)],
            WELLTEST_STOP_TIME_COLUMN: [datetime(2025, 1, 1, 3), datetime(2025, 1, 1, 8)],
            WELL_NAME_COLUMN: ["Well1", "Well1"],
            SEPARATOR_NAME_COLUMN: ["Sep1", "Sep1"],
        }
    )

    # Create process data with cumulative volumes
    process_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(10)],
            "oil_volume": [100.0 + i * 10.0 for i in range(10)],
            "water_volume": [50.0 + i * 5.0 for i in range(10)],
            "gas_volume": [200.0 + i * 20.0 for i in range(10)],
        }
    )

    field_mapping = FieldMapping(
        mapping={
            "timestamps_column": TIME_COLUMN,
            "wells": [],
            "separators": [
                {
                    "name": "Sep1",
                    "oil_column": "oil_volume",
                    "water_column": "water_volume",
                    "gas_column": "gas_volume",
                    "oil_unit": "bbl",
                    "water_unit": "bbl",
                    "gas_unit": "mcf",
                }
            ],
        }
    )

    result = _get_welltest_production_for_intervals(
        well_test_dataframe=welltest_df,
        process_dataframe=process_df,
        field_mapping=field_mapping,
    )

    # Should have production columns
    assert SEPARATOR_NAME_COLUMN in result.columns
    assert f"{PRODUCTION_COLUMNS['oil']}_{STANDARD_VOLUME_UNITS['oil']}" in result.columns
    assert f"{PRODUCTION_COLUMNS['water']}_{STANDARD_VOLUME_UNITS['water']}" in result.columns
    assert f"{PRODUCTION_COLUMNS['gas']}_{STANDARD_VOLUME_UNITS['gas']}" in result.columns

    # Check production values are calculated (difference between last and first)
    assert len(result) == 2
    # Interval 1: indices 0-3, oil: 130-100 = 30
    assert result[f"{PRODUCTION_COLUMNS['oil']}_{STANDARD_VOLUME_UNITS['oil']}"][0] == 30.0


def test_get_welltest_production_for_intervals_with_missing_stop():
    """Test production calculation with missing stop time."""
    welltest_df = pl.DataFrame(
        {
            WELLTEST_START_TIME_COLUMN: [datetime(2025, 1, 1, 0)],
            WELLTEST_STOP_TIME_COLUMN: [None],
            WELL_NAME_COLUMN: ["Well1"],
            SEPARATOR_NAME_COLUMN: ["Sep1"],
        }
    )

    process_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
            "oil_volume": [100.0 + i * 10.0 for i in range(5)],
        }
    )

    field_mapping = FieldMapping(
        mapping={
            "timestamps_column": TIME_COLUMN,
            "wells": [],
            "separators": [
                {
                    "name": "Sep1",
                    "oil_column": "oil_volume",
                    "water_column": "water_volume",
                    "gas_column": "gas_volume",
                    "oil_unit": "bbl",
                    "water_unit": "bbl",
                    "gas_unit": "mcf",
                }
            ],
        }
    )
    result = _get_welltest_production_for_intervals(
        well_test_dataframe=welltest_df,
        process_dataframe=process_df,
        field_mapping=field_mapping,
    )

    # Should handle missing stop time gracefully
    assert len(result) == 1
    assert result[f"{PRODUCTION_COLUMNS['oil']}_{STANDARD_VOLUME_UNITS['oil']}"][0] is None


def test_calculate_welltest_spidervalve():
    """Test full welltest calculation with spidervalve scheduling."""
    # Create field mapping with well and separator
    field_mapping = FieldMapping(
        mapping={
            "timestamps_column": TIME_COLUMN,
            "wells": [
                {
                    "name": "Well1",
                    "separator_scheduling": [
                        {"separator_name": "Sep1", "scheduling_column": "spider_valve"}
                    ],
                }
            ],
            "separators": [
                {
                    "name": "Sep1",
                    "oil_column": "oil_volume",
                    "water_column": "water_volume",
                    "gas_column": "gas_volume",
                    "oil_unit": "bbl",
                    "water_unit": "bbl",
                    "gas_unit": "mcf",
                }
            ],
        }
    )

    # Create process data
    process_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(10)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(10)],
            "spider_valve": [0, 0, 1, 1, 1, 0, 0, 1, 1, 0],
            "oil_volume": [100.0 + i * 10.0 for i in range(10)],
            "water_volume": [50.0 + i * 5.0 for i in range(10)],
            "gas_volume": [200.0 + i * 20.0 for i in range(10)],
        }
    )

    result = calculate_welltest(
        dataframe=process_df, field_mapping=field_mapping, scheduling_type="spidervalve"
    )

    # Should have well test intervals with production
    assert len(result) >= 1
    assert WELL_NAME_COLUMN in result.columns
    assert SEPARATOR_NAME_COLUMN in result.columns
    assert WELLTEST_START_TIME_COLUMN in result.columns
    assert WELLTEST_STOP_TIME_COLUMN in result.columns
    assert f"{PRODUCTION_COLUMNS['oil']}_{STANDARD_VOLUME_UNITS['oil']}" in result.columns


def test_calculate_welltest_multiple_wells():
    """Test welltest calculation with multiple wells."""
    field_mapping = FieldMapping(
        mapping={
            "timestamps_column": TIME_COLUMN,
            "wells": [
                {
                    "name": "Well1",
                    "separator_scheduling": [
                        {"separator_name": "Sep1", "scheduling_column": "spider_valve_1"}
                    ],
                },
                {
                    "name": "Well2",
                    "separator_scheduling": [
                        {"separator_name": "Sep1", "scheduling_column": "spider_valve_2"}
                    ],
                },
            ],
            "separators": [
                {
                    "name": "Sep1",
                    "oil_column": "oil_volume",
                    "water_column": "water_volume",
                    "gas_column": "gas_volume",
                    "oil_unit": "bbl",
                    "water_unit": "bbl",
                    "gas_unit": "mcf",
                }
            ],
        }
    )

    process_df = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(10)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(10)],
            "spider_valve_1": [0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            "spider_valve_2": [0, 0, 0, 0, 0, 1, 1, 1, 0, 0],
            "oil_volume": [100.0 + i * 10.0 for i in range(10)],
            "water_volume": [50.0 + i * 5.0 for i in range(10)],
            "gas_volume": [200.0 + i * 20.0 for i in range(10)],
        }
    )

    result = calculate_welltest(
        dataframe=process_df, field_mapping=field_mapping, scheduling_type="spidervalve"
    )

    # Should have intervals for both wells
    assert len(result) >= 2
    well_names = result[WELL_NAME_COLUMN].unique().to_list()
    assert "Well1" in well_names
    assert "Well2" in well_names


def test_calculate_welltest_empty_dataframe():
    """Test welltest calculation with empty DataFrame."""
    field_mapping = FieldMapping(
        mapping={
            "timestamps_column": TIME_COLUMN,
            "wells": [
                {
                    "name": "Well1",
                    "separator_scheduling": [
                        {"separator_name": "Sep1", "scheduling_column": "spider_valve"}
                    ],
                }
            ],
            "separators": [
                {
                    "name": "Sep1",
                    "oil_column": "oil",
                    "water_column": "water",
                    "gas_column": "gas",
                    "oil_unit": "bbl",
                    "water_unit": "bbl",
                    "gas_unit": "mcf",
                }
            ],
        }
    )

    process_df = pl.DataFrame(
        {
            TIME_COLUMN: [],
            UNIX_TIME_COLUMN: [],
            "spider_valve": [],
        },
        schema={
            TIME_COLUMN: pl.Datetime,
            UNIX_TIME_COLUMN: pl.Int64,
            "spider_valve": pl.Int8,
        },
    )

    result = calculate_welltest(
        dataframe=process_df, field_mapping=field_mapping, scheduling_type="spidervalve"
    )

    # Should handle empty DataFrame gracefully
    assert result is not None
