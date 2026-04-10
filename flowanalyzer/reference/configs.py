"""This module defines configuration classes for preprocessing reference data."""

from dagster import Config


class LoadRawProcessDataConfig(Config):
    """Configuration class for loading selected data from raw process data files."""

    filter_string: str = "Foster"
    file_extension: str = "csv"
    header: list[int] = [0]  # noqa: RUF012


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


class TimeWindowConfig(Config):
    """Configuration class for selecting data within a time window."""

    start_time: str = "2020-01-01 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2030-12-31 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"


class ComputeUnixTimestampConfig(Config):
    """Configuration class for adding the Unix timestamp columns in a DataFrame."""

    timezone: str | None = "America/North_Dakota/Center"  # NOTE: DST conversion issue exists


class AlignTimeConfig(Config):
    """
    Configuration class for aligning time in reference data.
    """

    time_window: TimeWindowConfig
    compute_unix_timestamp: ComputeUnixTimestampConfig


class CalculateFlowConfig(Config):
    """Configuration class for calculating flow rates from volume data in reference data."""

    min_interval_seconds: int = 1
    max_interval_seconds: int = 24 * 3600  # 24 hours in seconds


class StandardizationConfig(Config):
    """
    Configuration class for standardizing reference data.

    remove_redundant_volume_rows: Whether to remove rows where all non-time columns have
    zero change, which can occur due to higher sampling of the mod bus device compared to
    actual sensor sampling. If True, such redundant rows will be removed to reduce noise
    in flow rate calculations.

    max_time_seconds_for_redundant_rows: Maximum time (in seconds) between kept rows when removing
    redundant volume rows. Even if values are stable, a row will be kept after this interval to
    preserve temporal information. Default: 900s (15 minutes).
    """

    remove_redundant_volume_rows: bool = True
    remove_duplicate_timestamp_rows: bool = True
    apply_gas_standardization: bool = False


class CleanedReferenceOutputConfig(Config):
    """
    Configuration class for saving output data to a specified path in a file format.

    Args:
        file_extension: The format of the output file (e.g., 'parquet').
    """

    file_extension: str = "parquet"


class CalculateWellTestConfig(Config):
    """Configuration class for calculating well test information from time-aligned process data."""

    scheduling_type: str = "spidervalve"
