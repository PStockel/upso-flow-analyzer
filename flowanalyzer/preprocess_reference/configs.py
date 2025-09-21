"""This module defines configuration classes for preprocessing reference data."""

from dagster import Config
from pydantic import Field


class TimeWindowConfig(Config):
    """Configuration for selecting data within a time window."""

    time_column: str | None = "time"
    start_time: str | None = None
    end_time: str | None = None


class ComputeUnixTimestampConfig(Config):
    """Configuration for adding the Unix timestamp columns in a DataFrame."""

    time_column: str | None = "time"
    timezone: str | None = "UTC"  # NOTE: DST conversion issue exists


class AlignTimeConfig(Config):
    """Configuration for preparing time column in a DataFrame."""

    time_window: TimeWindowConfig | None = None
    compute_unix_timestamp: ComputeUnixTimestampConfig | None = None
    align_time_to_interval: bool = True


class StandardizeColumnNamesConfig(Config):
    """Configuration for standardizing column names in a DataFrame."""

    index_mappings: dict[int, str] | None = None
    replacements: dict[str, str] = Field(
        default_factory=lambda: {
            "(": "",
            ")": "",
            "[": "",
            "]": "",
            "{": "",
            "}": "",
        }
    )


class ConvertUnitsConfig(Config):
    """Configuration for converting units in a DataFrame."""

    unit_map: dict[str, dict[str, str]] | None = None


class ReplaceCharactersConfig(Config):
    """Configuration for replacing characters in specified columns of a DataFrame."""

    columns: list[str]
    characters_to_replace: dict[str, str]


class StandardizeConfig(Config):
    """Configuration for standardizing data except for the time column of the DataFrame."""

    standardize_column_names: StandardizeColumnNamesConfig | None = None
    clean_redundant_columns: bool = False
    clean_redundant_rows: bool = False
    convert_units: ConvertUnitsConfig | None = None
    replace_characters: ReplaceCharactersConfig | None = None


class FilterByColumnsConfig(Config):
    """Configuration for removing specified columns from a DataFrame."""

    columns_to_remove: list[str]


class FilterByAttributesConfig(Config):
    """Configuration for filtering a DataFrame by attributes."""

    # TODO: better naming
    required_non_null: list[str] = None
    invalid_values_per_col: dict[str, list] = None


class FilterConfig(Config):
    """Configuration for filtering a DataFrame based on various criteria."""

    filter_by_columns: FilterByColumnsConfig | None = None
    filter_by_attributes: FilterByAttributesConfig | None = None


class CalculateConfig(Config):
    """Configuration for calculating flow rate per second based on volume and time."""

    volume_column: str | None = "volume"
    time_column: str | None = "unix_timestamp"


class InterpolateConfig(Config):
    """Configuration for interpolating missing values in a DataFrame."""

    frequency: str | None = None
    method: str | None = None


class CalculateFlowConfig(Config):
    """Configuration for flow calculation and interpolation (placeholder) of volume data."""

    calculate_flow_rate: CalculateConfig | None = None
    interpolate: InterpolateConfig | None = None


class GroupConfig(Config):
    """Configuration for grouping a DataFrame by a time column.
    Examples of time groups include 'year', 'year-month', 'year-month-day'.
    """

    time_column: str | None = None
    time_group: str | None = None


class CleanedReferenceOutputConfig(Config):
    """
    Parameters for saving output data to a specified path in a file format.

    Args:
        file_extension: The format of the output file (e.g., 'parquet').
    """

    file_extension: str = ".parquet"
