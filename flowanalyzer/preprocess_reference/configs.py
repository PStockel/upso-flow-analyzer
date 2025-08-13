"""This module defines configuration classes for preprocessing reference data."""

from dagster import Config
from pydantic import Field


class RawReferenceConfig(Config):
    """
    Parameters for loading a file from a local path or blob storage.
    Args:
        filter_str (str | None): Optional filter string to apply to the data.
        file_extension (str): File extension to filter files, e.g., ".csv", ".xlsx".
        well_type (str): Type of well, e.g., "gaslift", "waterflood", etc.
        header (list[int]): Row indices to use as column headers.
        column_groups (dict[str, list[int]] | None): Mapping of column groups.
    """

    filter_str: str | None = None
    file_extension: str = ".csv"
    well_type: str | None = "gaslift"
    header: list[int] | None = Field(default_factory=lambda: [0])
    column_groups: dict[str, list[int]] | None = None


class StandardizeColumnNamesConfig(Config):
    """Configuration for standardizing column names in a DataFrame."""

    replacements: dict[str, str] = Field(
        default_factory=lambda: {
            " ": "_",
            "-": "_",
            ".": "_",
            "/": "_",
            "(": "",
            ")": "",
            "[": "",
            "]": "",
            "{": "",
            "}": "",
        }
    )


class StandardizeTimestampConfig(Config):
    """Configuration for adding the Unix timestamp columns in a DataFrame."""

    time_col: str | None = "Time_Raw"
    timezone: str | None = "UTC"  # NOTE: DST conversion issue exists


class ConvertUnitsConfig(Config):
    """Configuration for converting units in a DataFrame."""

    unit_map: dict[str, dict[str, str]]


class ReplaceCharactersConfig(Config):
    """Configuration for replacing characters in specified columns of a DataFrame."""

    columns: list[str]
    characters_to_replace: dict[str, str]


class StandardizeConfig(Config):
    """Configuration for standardizing various aspects of the DataFrame."""

    standardize_column_names: StandardizeColumnNamesConfig | None = None
    standardize_timestamp: StandardizeTimestampConfig | None = None
    clean_redundant_columns: bool = False
    clean_redundant_rows: bool = False
    convert_units: ConvertUnitsConfig | None = None
    replace_characters: ReplaceCharactersConfig | None = None


class FilterByColumnsConfig(Config):
    """Configuration for removing specified columns from a DataFrame."""

    columns_to_remove: list[str]


class FilterByTimeConfig(Config):
    """Configuration for filtering a DataFrame by a time range."""

    time_col: str
    start_time: str | None = None
    end_time: str | None = None


class FilterByAttributesConfig(Config):
    """Configuration for filtering a DataFrame by attributes."""

    # TODO: better naming
    required_non_null: list[str] = None
    invalid_values_per_col: dict[str, list] = None


class FilterConfig(Config):
    """Configuration for filtering a DataFrame based on various criteria."""

    filter_by_columns: FilterByColumnsConfig | None = None
    filter_by_time: FilterByTimeConfig | None = None
    filter_by_attributes: FilterByAttributesConfig | None = None


class InterpolateConfig(Config):
    """Configuration for interpolating missing values in a DataFrame."""

    freq: str | None = None
    method: str | None = None


class GroupConfig(Config):
    """Configuration for grouping a DataFrame by a time column.
    Args:
        time_col: The column to group by.
        time_group: The time group to use (e.g., 'year', 'year-month', 'year-month-day').
    """

    time_col: str | None = None
    time_group: str | None = None


class OutputFinalConfig(Config):
    """
    Parameters for saving output data to a specified path in a file format.

    Args:
        file_extension: The format of the output file (e.g., 'parquet').
    """

    file_extension: str = ".parq"
