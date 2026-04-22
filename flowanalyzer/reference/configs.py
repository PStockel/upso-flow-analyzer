"""This module defines configuration classes for preprocessing reference data."""

from dagster import Config
from flowanalyzer.constants import SECONDS_IN_DAY


class LoadRawProcessDataConfig(Config):
    """Configuration class for loading selected data from raw process data files."""

    filter_string: str = "Foster"
    file_extension: str = "csv"
    header: list[int] = [0]  # noqa: RUF012
    start_time: str = ""  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = ""  # Format: "%Y-%m-%d %H:%M:%S"
    time_format: str = ""  # Format of timestamp in filename for filtering files


class LoadRawWellTestConfig(Config):
    """Configuration class for loading selected data from raw well test files."""

    filter_string: str = "WellTestReport"
    file_extension: str = "xlsx"
    header: list[int] = [0]  # noqa: RUF012

    start_time_column: int = 6
    end_time_column: int = 7
    well_name_column: int = 0
    separator_name_column: int = 4
    oil_production_column: int = 9
    oil_unit: str = "bbl"
    water_unit: str = "bbl"
    water_production_column: int = 10
    gas_production_column: int = 11
    gas_unit: str = "mcf"
    casing_pressure_column: int = -1
    casing_pressure_unit: str = "psig"
    tubing_pressure_column: int = -1
    tubing_pressure_unit: str = "psig"


class AlignTimeConfig(Config):
    """
    Configuration class for aligning time in reference data.
    """

    start_time: str = "2020-01-01 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2030-12-31 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    timezone: str | None = "America/North_Dakota/Center"  # NOTE: DST conversion issue exists


class CalculateFlowConfig(Config):
    """Configuration class for calculating flow rates from volume data in reference data."""

    min_interval_seconds: int = 1
    max_interval_seconds: int = SECONDS_IN_DAY  # 24 hours in seconds


class StandardizationConfig(Config):
    """
    Configuration class for standardizing reference data."""

    remove_redundant_volume_rows: bool = True
    remove_duplicate_timestamp_rows: bool = True
    apply_gas_standardization: bool = False


class CleanedReferenceOutputConfig(Config):
    """Configuration class for saving output data to a specified path in a file format."""

    file_extension: str = "parquet"


class CalculateWellTestConfig(Config):
    """Configuration class for calculating well test information from time-aligned process data."""

    scheduling_type: str = "spidervalve"
