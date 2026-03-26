"""Shared test fixtures for flowanalyzer.reference tests."""

import logging
from datetime import datetime, timedelta

import polars as pl
import pytest

from flowanalyzer.reference.core.field import FieldMapping, SeparatorMapping, WellMapping
from flowanalyzer.reference.core.schema import TIME_COLUMN, UNIX_TIME_COLUMN


@pytest.fixture
def temp_logger() -> logging.Logger:
    """Create a temporary logger for testing."""
    logger = logging.getLogger("test_logger")
    logger.setLevel(logging.INFO)
    return logger


@pytest.fixture
def sample_well_mapping() -> WellMapping:
    """Create a sample WellMapping for testing."""
    mapping_dict = {
        "name": "Well1",
        "partial_name": "W1",
        "casing_press_column": "casing_pressure",
        "casing_press_unit": "psig",
        "tubing_press_column": "tubing_pressure",
        "tubing_press_unit": "psig",
        "injection_rate_column": "gas_injection_rate",
        "injection_rate_unit": "mscf/d",
        "injection_volume_column": "gas_injection_volume",
        "injection_volume_unit": "mscf",
        "separator_scheduling": [{"separator_name": "Sep1", "scheduling_column": "spider_valve"}],
    }
    return WellMapping(mapping=mapping_dict)


@pytest.fixture
def sample_separator_mapping() -> SeparatorMapping:
    """Create a sample SeparatorMapping for testing."""
    mapping_dict = {
        "name": "Sep1",
        "partial_name": "S1",
        "oil_column": "oil_volume_sep1",
        "oil_unit": "bbl",
        "water_column": "water_volume_sep1",
        "water_unit": "bbl",
        "gas_column": "gas_volume_sep1",
        "gas_unit": "mcf",
        "gas_press_column": "gas_pressure_sep1",
        "gas_press_unit": "psig",
        "gas_temp_column": "gas_temperature_sep1",
        "gas_temp_unit": "degF",
    }
    return SeparatorMapping(mapping=mapping_dict)


@pytest.fixture
def sample_field_mapping(
    sample_well_mapping: WellMapping, sample_separator_mapping: SeparatorMapping
) -> FieldMapping:
    """Create a sample FieldMapping for testing."""
    field_dict = {
        "field_name": "TestField",
        "tenant_id": "test_tenant",
        "field_id": "field_001",
        "wells": [
            {
                "name": "Well1",
                "partial_name": "W1",
                "casing_press_column": "casing_pressure",
                "casing_press_unit": "psig",
                "tubing_press_column": "tubing_pressure",
                "tubing_press_unit": "psig",
                "injection_rate_column": "gas_injection_rate",
                "injection_rate_unit": "mscf/d",
                "separator_scheduling": [
                    {"separator_name": "Sep1", "scheduling_column": "spider_valve"}
                ],
            }
        ],
        "separators": [
            {
                "name": "Sep1",
                "partial_name": "S1",
                "oil_column": "oil_volume_sep1",
                "oil_unit": "bbl",
                "water_column": "water_volume_sep1",
                "water_unit": "bbl",
                "gas_column": "gas_volume_sep1",
                "gas_unit": "mcf",
                "gas_press_column": "gas_pressure_sep1",
                "gas_press_unit": "psig",
                "gas_temp_column": "gas_temperature_sep1",
                "gas_temp_unit": "degF",
            }
        ],
    }
    return FieldMapping(mapping=field_dict)


def create_process_dataframe(
    rows: int = 100,
    phases: list[str] | None = None,
    start_time: datetime | None = None,
    interval: str = "1h",
    with_unix_time: bool = False,
) -> pl.DataFrame:
    """Factory function to create a process DataFrame for testing.

    Args:
        rows: Number of rows to generate.
        phases: List of phases to include (oil, water, gas). Defaults to all phases.
        start_time: Starting datetime. Defaults to 2025-01-01 00:00:00.
        interval: Time interval between rows (e.g., '1h', '30m'). Defaults to '1h'.
        with_unix_time: Whether to include Unix timestamp column.

    Returns:
        Polars DataFrame with test process data.
    """
    if phases is None:
        phases = ["oil", "water", "gas"]
    if start_time is None:
        start_time = datetime(2025, 1, 1, 0, 0, 0)

    # Generate time series
    times = [start_time + timedelta(hours=i) for i in range(rows)]

    data = {TIME_COLUMN: times}

    # Add production columns for each phase
    if "oil" in phases:
        data["oil_volume_sep1"] = [100.0 + i * 10.0 for i in range(rows)]
    if "water" in phases:
        data["water_volume_sep1"] = [50.0 + i * 5.0 for i in range(rows)]
    if "gas" in phases:
        data["gas_volume_sep1"] = [200.0 + i * 20.0 for i in range(rows)]
        data["gas_pressure_sep1"] = [100.0 + (i % 10) * 2.0 for i in range(rows)]
        data["gas_temperature_sep1"] = [60.0 + (i % 5) * 1.0 for i in range(rows)]

    df = pl.DataFrame(data)

    if with_unix_time:
        df = df.with_columns(
            pl.col(TIME_COLUMN).dt.epoch(time_unit="s").cast(pl.Int64).alias(UNIX_TIME_COLUMN)
        )

    return df


def create_welltest_dataframe(
    wells: list[str] | None = None,
    intervals: list[tuple[datetime, datetime]] | None = None,
) -> pl.DataFrame:
    """Factory function to create a welltest DataFrame for testing.

    Args:
        wells: List of well names. Defaults to ['Well1', 'Well2'].
        intervals: List of (start_time, stop_time) tuples. Defaults to 3 intervals over 3 days.

    Returns:
        Polars DataFrame with test welltest data.
    """
    if wells is None:
        wells = ["Well1", "Well2"]
    if intervals is None:
        base_time = datetime(2025, 1, 1, 0, 0, 0)
        intervals = [
            (base_time, base_time + timedelta(days=1)),
            (base_time + timedelta(days=1), base_time + timedelta(days=2)),
            (base_time + timedelta(days=2), base_time + timedelta(days=3)),
        ]

    data = {
        "well_name": [wells[i % len(wells)] for i in range(len(intervals))],
        "start_time": [start for start, _ in intervals],
        "stop_time": [stop for _, stop in intervals],
        "oil_production": [100.0 + i * 50.0 for i in range(len(intervals))],
        "water_production": [50.0 + i * 20.0 for i in range(len(intervals))],
        "gas_production": [200.0 + i * 100.0 for i in range(len(intervals))],
    }

    return pl.DataFrame(data)


def create_gaslift_dataframe(
    rows: int = 100,
    wells: list[str] | None = None,
    start_time: datetime | None = None,
    with_pressure: bool = True,
) -> pl.DataFrame:
    """Factory function to create a gaslift DataFrame for testing.

    Args:
        rows: Number of rows to generate.
        wells: List of well names. Defaults to ['Well1'].
        start_time: Starting datetime. Defaults to 2025-01-01 00:00:00.
        with_pressure: Whether to include pressure columns.

    Returns:
        Polars DataFrame with test gaslift data.
    """
    if wells is None:
        wells = ["Well1"]
    if start_time is None:
        start_time = datetime(2025, 1, 1, 0, 0, 0)

    times = [start_time + timedelta(hours=i) for i in range(rows)]

    data = {
        TIME_COLUMN: times,
        "well_name": [wells[i % len(wells)] for i in range(rows)],
        "gas_injection_rate": [100.0 + i * 5.0 for i in range(rows)],
        "gas_injection_volume": [1000.0 + i * 50.0 for i in range(rows)],
    }

    if with_pressure:
        data["casing_pressure"] = [500.0 + (i % 20) * 10.0 for i in range(rows)]
        data["tubing_pressure"] = [400.0 + (i % 15) * 8.0 for i in range(rows)]

    return pl.DataFrame(data)


@pytest.fixture
def sample_process_dataframe() -> pl.DataFrame:
    """Create a sample process DataFrame for testing."""
    return create_process_dataframe(rows=100, with_unix_time=True)


@pytest.fixture
def sample_welltest_dataframe() -> pl.DataFrame:
    """Create a sample welltest DataFrame for testing."""
    return create_welltest_dataframe()


@pytest.fixture
def sample_gaslift_dataframe() -> pl.DataFrame:
    """Create a sample gaslift DataFrame for testing."""
    return create_gaslift_dataframe(rows=100, with_pressure=True)
