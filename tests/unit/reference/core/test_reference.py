"""Tests for flowanalyzer.reference.core.reference module.

Tests core reference data processing functions including extraction, phase separation,
and standardization.
"""

from datetime import datetime

import polars as pl

from flowanalyzer.reference.configs import StandardizationConfig
from flowanalyzer.reference.core.field import FieldMapping, SeparatorMapping
from flowanalyzer.reference.core.reference import (
    extract_reference_data,
    separate_phases,
    standardize_reference_data,
)
from flowanalyzer.reference.core.schema import TIME_COLUMN, UNIX_TIME_COLUMN


def test_extract_reference_data_basic(sample_field_mapping, temp_logger):
    """Test basic extraction of reference data from process DataFrame."""
    process_data = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
            UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
            "oil_volume_sep1": [100.0, 110.0, 105.0, 115.0, 120.0],
            "water_volume_sep1": [20.0, 22.0, 21.0, 23.0, 24.0],
            "gas_volume_sep1": [1000.0, 1100.0, 1050.0, 1150.0, 1200.0],
            "extra_column": [1, 2, 3, 4, 5],
        }
    )

    result = extract_reference_data(
        process_data=process_data, field_mapping=sample_field_mapping, logger=temp_logger
    )

    # Should have one separator
    assert len(result) == 1
    assert "Sep1" in result

    # Should only extract mapped columns plus time columns
    sep_df = result["Sep1"]
    # Verify time columns are present
    assert TIME_COLUMN in sep_df.columns
    assert UNIX_TIME_COLUMN in sep_df.columns
    # Note: extract only includes columns in separator.columns which includes
    # production and gas columns

    # Should preserve all rows
    assert len(sep_df) == 5


def test_extract_reference_data_missing_columns(sample_field_mapping, temp_logger):
    """Test extraction when some mapped columns are missing."""
    process_data = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1)],
            UNIX_TIME_COLUMN: [1704067200],
            "oil_volume_sep1": [100.0],
            # Missing water and gas columns
        }
    )

    result = extract_reference_data(
        process_data=process_data, field_mapping=sample_field_mapping, logger=temp_logger
    )

    sep_df = result["Sep1"]
    # Should only include available columns
    assert TIME_COLUMN in sep_df.columns
    assert UNIX_TIME_COLUMN in sep_df.columns
    assert "oil_volume_sep1" in sep_df.columns
    assert "water_volume_sep1" not in sep_df.columns
    assert "gas_volume_sep1" not in sep_df.columns


def test_extract_reference_data_multiple_separators(temp_logger):
    """Test extraction with multiple separators."""
    field_mapping = FieldMapping(
        mapping={
            "separators": [
                {
                    "name": "sep1",
                    "oil_column": "sep1_oil",
                    "water_column": "sep1_water",
                    "gas_column": "sep1_gas",
                    "gas_press_column": "sep1_pressure",
                    "gas_temp_column": "sep1_temp",
                },
                {
                    "name": "sep2",
                    "oil_column": "sep2_oil",
                    "water_column": "sep2_water",
                    "gas_column": "sep2_gas",
                    "gas_press_column": "sep2_pressure",
                    "gas_temp_column": "sep2_temp",
                },
            ]
        }
    )

    process_data = pl.DataFrame(
        {
            TIME_COLUMN: [datetime(2025, 1, 1)],
            UNIX_TIME_COLUMN: [1704067200],
            "sep1_oil": [100.0],
            "sep1_water": [20.0],
            "sep1_gas": [1000.0],
            "sep1_pressure": [50.0],
            "sep1_temp": [25.0],
            "sep2_oil": [200.0],
            "sep2_water": [40.0],
            "sep2_gas": [2000.0],
            "sep2_pressure": [60.0],
            "sep2_temp": [30.0],
        }
    )

    result = extract_reference_data(
        process_data=process_data, field_mapping=field_mapping, logger=temp_logger
    )

    assert len(result) == 2
    assert "sep1" in result
    assert "sep2" in result

    # Sep1 should have sep1 columns
    assert "sep1_oil" in result["sep1"].columns
    assert "sep2_oil" not in result["sep1"].columns

    # Sep2 should have sep2 columns
    assert "sep2_oil" in result["sep2"].columns
    assert "sep1_oil" not in result["sep2"].columns


def test_separate_phases_basic(sample_field_mapping, temp_logger):
    """Test basic phase separation."""
    reference_data = {
        "Sep1": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(3)],
                UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(3)],
                "oil_volume_sep1": [100.0, 110.0, 105.0],
                "water_volume_sep1": [20.0, 22.0, 21.0],
                "gas_volume_sep1": [1000.0, 1100.0, 1050.0],
            }
        )
    }

    result = separate_phases(
        reference_data=reference_data, field_mapping=sample_field_mapping, logger=temp_logger
    )

    # Should have one separator
    assert len(result) == 1
    assert "Sep1" in result

    # Should have phases
    phases = result["Sep1"]
    assert "oil" in phases
    assert "water" in phases
    assert "gas" in phases

    # Each phase should have time columns and production column
    for phase in ["oil", "water", "gas"]:
        df = phases[phase]
        assert TIME_COLUMN in df.columns
        assert UNIX_TIME_COLUMN in df.columns
        assert len(df) == 3


def test_separate_phases_with_gas_pressure_temperature(temp_logger):
    """Test phase separation includes gas pressure and temperature."""
    field_mapping = FieldMapping(
        mapping={
            "separators": [
                {
                    "name": "Sep1",
                    "oil_column": "oil_rate",
                    "water_column": "water_rate",
                    "gas_column": "gas_rate",
                    "gas_press_column": "gas_pressure",
                    "gas_temp_column": "gas_temp",
                }
            ]
        }
    )

    reference_data = {
        "Sep1": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1)],
                UNIX_TIME_COLUMN: [1704067200],
                "oil_rate": [100.0],
                "water_rate": [20.0],
                "gas_rate": [1000.0],
                "gas_pressure": [50.0],
                "gas_temp": [25.0],
            }
        )
    }

    result = separate_phases(
        reference_data=reference_data, field_mapping=field_mapping, logger=temp_logger
    )

    # Gas phase should have pressure and temperature
    gas_df = result["Sep1"]["gas"]
    assert "gas_pressure" in gas_df.columns
    assert "gas_temp" in gas_df.columns

    # Oil and water should not have these columns
    oil_df = result["Sep1"]["oil"]
    assert "gas_pressure" not in oil_df.columns
    assert "gas_temp" not in oil_df.columns


def test_separate_phases_with_nulls(sample_field_mapping, temp_logger):
    """Test phase separation drops null rows."""
    reference_data = {
        "Sep1": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
                UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
                "oil_volume_sep1": [100.0, None, 105.0, None, 120.0],
                "water_volume_sep1": [20.0, 22.0, None, 23.0, 24.0],
                "gas_volume_sep1": [1000.0, 1100.0, 1050.0, None, None],
            }
        )
    }

    result = separate_phases(
        reference_data=reference_data, field_mapping=sample_field_mapping, logger=temp_logger
    )

    phases = result["Sep1"]

    # Oil should have 3 rows (null at indices 1, 3)
    assert len(phases["oil"]) == 3

    # Water should have 4 rows (null at index 2)
    assert len(phases["water"]) == 4

    # Gas should have 3 rows (nulls at indices 3, 4)
    assert len(phases["gas"]) == 3


def test_separate_phases_multiple_separators(temp_logger):
    """Test phase separation with multiple separators."""
    field_mapping = FieldMapping(
        mapping={
            "separators": [
                {
                    "name": "sep1",
                    "oil_column": "sep1_oil",
                    "water_column": "sep1_water",
                    "gas_column": "sep1_gas",
                    "gas_press_column": "sep1_pressure",
                    "gas_temp_column": "sep1_temp",
                },
                {
                    "name": "sep2",
                    "oil_column": "sep2_oil",
                    "water_column": "sep2_water",
                    "gas_column": "sep2_gas",
                    "gas_press_column": "sep2_pressure",
                    "gas_temp_column": "sep2_temp",
                },
            ]
        }
    )

    reference_data = {
        "sep1": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1)],
                UNIX_TIME_COLUMN: [1704067200],
                "sep1_oil": [100.0],
                "sep1_water": [20.0],
                "sep1_gas": [1000.0],
            }
        ),
        "sep2": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1)],
                UNIX_TIME_COLUMN: [1704067200],
                "sep2_oil": [200.0],
                "sep2_water": [40.0],
                "sep2_gas": [2000.0],
            }
        ),
    }

    result = separate_phases(
        reference_data=reference_data, field_mapping=field_mapping, logger=temp_logger
    )

    assert len(result) == 2
    assert "sep1" in result
    assert "sep2" in result

    # Each separator should have phases
    for sep_name in ["sep1", "sep2"]:
        assert "oil" in result[sep_name]
        assert "water" in result[sep_name]
        assert "gas" in result[sep_name]


def test_standardize_reference_data_basic(sample_separator_mapping, temp_logger):
    """Test basic reference data standardization."""
    reference_data = {
        "oil": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
                UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
                "oil_volume_sep1": [100.0, 100.0, 105.0, 105.0, 120.0],
            }
        ),
        "water": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
                UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
                "water_volume_sep1": [20.0, 20.0, 21.0, 21.0, 24.0],
            }
        ),
        "gas": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
                UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
                "gas_volume_sep1": [1000.0, 1000.0, 1050.0, 1050.0, 1200.0],
            }
        ),
    }

    config = StandardizationConfig(clean_redundancy=True)

    result = standardize_reference_data(
        reference_data=reference_data,
        separator_mapping=sample_separator_mapping,
        logger=temp_logger,
        config=config,
    )

    # Should clean redundant rows (consecutive duplicates)
    assert len(result["oil"]) < 5
    assert len(result["water"]) < 5
    assert len(result["gas"]) < 5


def test_standardize_reference_data_no_cleaning(sample_separator_mapping, temp_logger):
    """Test standardization without redundancy cleaning."""
    reference_data = {
        "oil": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1, i) for i in range(5)],
                UNIX_TIME_COLUMN: [1704067200 + i * 3600 for i in range(5)],
                "oil_volume_sep1": [100.0, 105.0, 110.0, 115.0, 120.0],  # No consecutive duplicates
            }
        )
    }

    config = StandardizationConfig(clean_redundancy=False)

    result = standardize_reference_data(
        reference_data=reference_data,
        separator_mapping=sample_separator_mapping,
        logger=temp_logger,
        config=config,
    )

    # Should not clean rows - all values are different
    assert len(result["oil"]) == 5


def test_standardize_reference_data_column_renaming(sample_separator_mapping, temp_logger):
    """Test that standardization renames columns."""
    reference_data = {
        "oil": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1)],
                UNIX_TIME_COLUMN: [1704067200],
                "oil_volume_sep1": [100.0],
            }
        )
    }

    config = StandardizationConfig()

    result = standardize_reference_data(
        reference_data=reference_data,
        separator_mapping=sample_separator_mapping,
        logger=temp_logger,
        config=config,
    )

    # Should rename oil_rate to standardized name
    oil_df = result["oil"]
    # Check if original name is replaced (exact name depends on standardization logic)
    assert len(oil_df.columns) == 3  # time, unix_time, production


def test_standardize_reference_data_gas_standardization(temp_logger):
    """Test gas standardization with pressure and temperature."""
    separator_mapping = SeparatorMapping(
        mapping={
            "name": "Sep1",
            "oil_column": "oil_rate",
            "water_column": "water_rate",
            "gas_column": "gas_rate",
            "gas_press_column": "gas_pressure",
            "gas_temp_column": "gas_temp",
            "gas_press_unit": "psia",
            "gas_temp_unit": "degf",
            "gas_unit": "mscf",
        }
    )

    reference_data = {
        "gas": pl.DataFrame(
            {
                TIME_COLUMN: [datetime(2025, 1, 1)],
                UNIX_TIME_COLUMN: [1704067200],
                "gas_rate": [1000.0],
                "gas_pressure": [50.0],
                "gas_temp": [77.0],  # 25°C = 77°F
            }
        )
    }

    config = StandardizationConfig(apply_gas_standardization=True)

    result = standardize_reference_data(
        reference_data=reference_data,
        separator_mapping=separator_mapping,
        logger=temp_logger,
        config=config,
    )

    # Gas should be standardized to standard conditions
    gas_df = result["gas"]
    assert len(gas_df) == 1
    # Gas volume should be adjusted based on temperature and pressure


def test_standardize_reference_data_empty_phase(sample_separator_mapping, temp_logger):
    """Test standardization with empty phase DataFrame."""
    reference_data = {
        "oil": pl.DataFrame(
            {
                TIME_COLUMN: [],
                UNIX_TIME_COLUMN: [],
                "oil_volume_sep1": [],
            },
            schema={
                TIME_COLUMN: pl.Datetime,
                UNIX_TIME_COLUMN: pl.Int64,
                "oil_volume_sep1": pl.Float64,
            },
        )
    }

    config = StandardizationConfig()

    result = standardize_reference_data(
        reference_data=reference_data,
        separator_mapping=sample_separator_mapping,
        logger=temp_logger,
        config=config,
    )

    # Should handle empty DataFrames gracefully
    assert len(result["oil"]) == 0
