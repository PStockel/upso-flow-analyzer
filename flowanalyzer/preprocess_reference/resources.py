"""Resources for reference data preprocessing"""

from dagster import ConfigurableResource

from flowanalyzer.data.configs import LoadRawReferencesConfig
from flowanalyzer.preprocess_reference.configs import (
    AlignTimeConfig,
    CalculateConfig,
    CalculateFlowConfig,
    CleanedReferenceOutputConfig,
    ComputeUnixTimestampConfig,
    ConvertUnitsConfig,
    FilterConfig,
    GroupConfig,
    StandardizeColumnNamesConfig,
    StandardizeConfig,
    TimeWindowConfig,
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
    gas_unit: str = "mscf"

    def get_load_raw_references_config(self) -> LoadRawReferencesConfig:
        """Get configuration for loading reference data files."""
        return LoadRawReferencesConfig(
            filter_str=self.filter_string,
            file_extension=self.file_extension,
            water_data_column=self.water_data_column,
            water_time_column=self.water_time_column,
            water_unit=self.water_unit,
            oil_data_column=self.oil_data_column,
            oil_time_column=self.oil_time_column,
            oil_unit=self.oil_unit,
            gas_data_column=self.gas_data_column,
            gas_time_column=self.gas_time_column,
            gas_unit=self.gas_unit,
        )

    def get_align_time_config(self) -> AlignTimeConfig:
        """Get configuration for aligning time of reference data."""
        return AlignTimeConfig(
            time_window=TimeWindowConfig(
                time_column="time",
                start_time=self.start_time,
                end_time=self.stop_time,
            ),
            compute_unix_timestamp=ComputeUnixTimestampConfig(),
        )

    def get_standardize_config(self) -> StandardizeConfig:
        """Get configuration for standardizing reference data."""
        return StandardizeConfig(
            standardize_column_names=StandardizeColumnNamesConfig(),
            convert_units=ConvertUnitsConfig(),
        )

    def get_filter_config(self) -> FilterConfig:
        """Get configuration for filtering reference data."""
        return FilterConfig()

    def get_calculate_flow_config(self) -> CalculateFlowConfig:
        """Get configuration for calculating flow from reference data."""
        return CalculateFlowConfig(
            calculate_flow_rate=CalculateConfig(),
        )

    def get_group_config(self) -> GroupConfig:
        """Get configuration for grouping reference data."""
        return GroupConfig()

    def get_cleaned_reference_output_config(self) -> CleanedReferenceOutputConfig:
        """Get configuration for the final output of the reference pipeline."""
        return CleanedReferenceOutputConfig(file_extension="csv", save_misc=False)
