"""Resources for reference data preprocessing"""

from dagster import ConfigurableResource

from flowanalyzer.data.configs import LoadRawReferencesConfig, RawReferenceGroupConfig
from flowanalyzer.preprocess_reference.configs import (
    CalculateFlowRateConfig,
    CleanedReferenceOutputConfig,
    ConvertUnitsConfig,
    FilterByTimeConfig,
    FilterConfig,
    GroupConfig,
    StandardizeColumnNamesConfig,
    StandardizeConfig,
    StandardizeTimestampConfig,
    TransformConfig,
)


class ReferencePipelineResource(ConfigurableResource):
    """Class for simplifying reference data preprocessing configuration in UI launchpad."""

    start_time: str = "2025-07-01 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-08-25 03:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    filter_string: str = "Foster"
    file_extension: str = ".csv"
    water_data_column: int = 1
    water_time_column: int = 0
    water_unit: str = "bbl"
    oil_data_column: int = 2
    oil_time_column: int = 0
    oil_unit: str = "bbl"
    gas_data_column: int = 3
    gas_time_column: int = 0
    gas_unit: str = "mcf"

    def _convert_config(self) -> tuple[dict, dict]:
        """Get column groups and unit conversions for loading reference data."""

        column_groups: dict[str, RawReferenceGroupConfig] = {}  # For data splitting

        specs = {
            "water": (self.water_unit.lower(), self.water_time_column, self.water_data_column),
            "oil": (self.oil_unit.lower(), self.oil_time_column, self.oil_data_column),
            "gas": (self.gas_unit.lower(), self.gas_time_column, self.gas_data_column),
        }

        for group_name, (unit_raw, t_col, d_col) in specs.items():
            unit = (unit_raw or "").lower()

            column_groups[group_name] = RawReferenceGroupConfig(
                column_indices=(t_col, d_col),
                unit=unit,
            )

        return column_groups

    def get_load_raw_references_config(self) -> LoadRawReferencesConfig:
        """Get configuration for loading reference data files."""
        return LoadRawReferencesConfig(
            filter_str=self.filter_string,
            file_extension=self.file_extension,
            extract_misc=False,
            column_groups=self._convert_config(),
        )

    def get_standardize_config(self) -> StandardizeConfig:
        """Get configuration for standardizing reference data."""
        return StandardizeConfig(
            standardize_column_names=StandardizeColumnNamesConfig(),
            standardize_timestamp=StandardizeTimestampConfig(),
            convert_units=ConvertUnitsConfig(),
        )

    def get_filter_config(self) -> FilterConfig:
        """Get configuration for filtering reference data."""
        return FilterConfig(
            filter_by_time=FilterByTimeConfig(
                time_col="time",
                start_time=self.start_time,
                end_time=self.stop_time,
            ),
        )

    def get_transform_config(self) -> TransformConfig:
        """Get configuration for transforming reference data."""
        return TransformConfig(
            calculate_flow_rate=CalculateFlowRateConfig(),
        )

    def get_group_config(self) -> GroupConfig:
        """Get configuration for grouping reference data."""
        return GroupConfig()

    def get_cleaned_reference_output_config(self) -> CleanedReferenceOutputConfig:
        """Get configuration for the final output of the reference pipeline."""
        return CleanedReferenceOutputConfig(file_extension="csv", save_misc=False)
