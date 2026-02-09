"""This module defines configuration classes for preprocessing reference data."""

from pydantic import Field

from dagster import Config


class LoadRawReferencesConfig(Config):
    """Configuration class for loading selected data from raw reference files."""

    filter_string: str = "FosterCTB_2026-01-20T0000"
    file_extension: str = "csv"
    header: list[int] = [0]  # noqa: RUF012
    water_data_column: int = 3
    water_time_column: int = 0
    water_unit: str = "bbl"
    oil_data_column: int = 1
    oil_time_column: int = 0
    oil_unit: str = "bbl"
    gas_data_column: int = 2
    gas_time_column: int = 0
    gas_unit: str = "mscf"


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


class StandardizeColumnNamesConfig(Config):
    """Configuration class for standardizing column names in a DataFrame."""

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
    """Configuration class for converting units in a DataFrame."""

    unit_map: dict[str, dict[str, str]] = Field(default_factory=dict)


class ReplaceCharactersConfig(Config):
    """Configuration class for replacing characters in specified columns of a DataFrame."""

    columns: list[str]
    characters_to_replace: dict[str, str]


class StandardizeConfig(Config):
    """Configuration class for standardizing data except for the time column of the DataFrame."""

    standardize_column_names: StandardizeColumnNamesConfig = Field(
        default_factory=StandardizeColumnNamesConfig
    )
    clean_redundant_columns: bool = True
    clean_redundant_rows: bool = True
    convert_units: ConvertUnitsConfig = Field(default_factory=ConvertUnitsConfig)
    replace_characters: ReplaceCharactersConfig | None = None


class FilterByColumnsConfig(Config):
    """Configuration class for removing specified columns from a DataFrame."""

    columns_to_remove: list[str]


class FilterByAttributesConfig(Config):
    """Configuration class for filtering a DataFrame by attributes."""

    required_non_null: list[str]
    invalid_values_per_col: dict[str, list]


class FilterConfig(Config):
    """Configuration class for filtering a DataFrame based on various criteria."""

    filter_by_columns: FilterByColumnsConfig | None = None
    filter_by_attributes: FilterByAttributesConfig | None = None


class CalculateConfig(Config):
    """Configuration class for calculating flow rate per second based on volume and time."""

    volume_column: str | None = "volume"
    time_column: str | None = "unix_timestamp"


class InterpolateConfig(Config):
    """Configuration class for interpolating missing values in a DataFrame."""

    frequency: str | None = None
    method: str | None = None


class CalculateFlowConfig(Config):
    """Configuration class for flow calculation and interpolation (placeholder) of volume data."""

    calculate_flow_rate: CalculateConfig = Field(default_factory=CalculateConfig)
    interpolate: InterpolateConfig | None = None


class WellFilterConfig(Config):
    """Configuration class for filtering wells based on minimum data points."""

    timestamp_maxdiff: int = 6 * 3600  # 6 hours
    timestamp_clusterdiff: int = 3600  # 1 hour


class CleanedReferenceOutputConfig(Config):
    """
    Configuration class for saving output data to a specified path in a file format.

    Args:
        file_extension: The format of the output file (e.g., 'parquet').
    """

    file_extension: str = "parquet"


class PreprocessReferenceOpConfig(Config):
    """Composite configuration for the reference preprocessing op job.

    This configuration class bundles all sub-configurations needed for the
    complete reference preprocessing pipeline, allowing unified configuration
    management for the job_preprocess_reference_ops job.

    Attributes:
        load_raw_references: Configuration for loading raw reference data.
        align_time: Configuration for time alignment and windowing.
        well_filter: Configuration for segmentation by well/cluster.
        cleaned_output: Configuration for output file format and storage.
    """

    load_raw_references: LoadRawReferencesConfig = Field(default_factory=LoadRawReferencesConfig)
    align_time: AlignTimeConfig = Field(
        default_factory=lambda: AlignTimeConfig(
            time_window=TimeWindowConfig(),
            compute_unix_timestamp=ComputeUnixTimestampConfig(),
        )
    )
    well_filter: WellFilterConfig = Field(default_factory=WellFilterConfig)
    cleaned_output: CleanedReferenceOutputConfig = Field(
        default_factory=CleanedReferenceOutputConfig
    )
