"""Resources for reference data preprocessing"""

from dagster import ConfigurableResource

from flowanalyzer.data.configs import LoadRawReferencesConfig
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
        standard_volume_unit = "m3"
        # custom_volume_units = ["bbl", "mcf"]

        column_groups: dict[str, list[int]] = {}
        unit_map: dict[str, dict[str, str]] = {}
        volume_columns: list[int] = []

        # group → (unit_str, time_col, data_col, base_unit_for_group)
        specs = {
            "water": (self.water_unit, self.water_time_column, self.water_data_column, "bbl"),
            "oil": (self.oil_unit, self.oil_time_column, self.oil_data_column, "bbl"),
            "gas": (self.gas_unit, self.gas_time_column, self.gas_data_column, "mcf"),
        }

        for group_name, (unit_raw, t_col, d_col, base_unit) in specs.items():
            unit = (unit_raw or "").lower()
            if not unit:
                continue

            # Always register the group columns
            column_groups[group_name] = [t_col, d_col]

            # Decide data type & build unit mapping
            if unit == base_unit:
                # Volume
                data_type = "volume"
                column_name = f"{data_type}_m3"
                unit_map[column_name] = {unit_raw: standard_volume_unit}
                volume_columns.append(column_name)
            elif unit.startswith(base_unit + "/"):
                # Rate
                data_type = "rate"
                time_period = unit.split("/", 1)[1]  # preserve original trailing part
                column_name = f"{data_type}_m3/s"
                unit_map[column_name] = {unit_raw: f"{standard_volume_unit}/{time_period}"}
            else:
                # Unknown/unsupported unit for this group → leave the group, skip mapping
                # (Alternatively: raise ValueError or log a warning.)
                continue

        return column_groups, unit_map, volume_columns

    def get_load_raw_references_config(self) -> LoadRawReferencesConfig:
        """Get configuration for loading reference data files."""
        return LoadRawReferencesConfig(
            filter_str=self.filter_string,
            file_extension=self.file_extension,
            extract_misc=False,
            column_groups=self._convert_config()[0],
        )

    def _get_convert_units_config(self) -> ConvertUnitsConfig:
        """Get configuration for converting units in reference data."""
        return ConvertUnitsConfig(unit_map=self._convert_config()[1])

    def get_standardize_config(self) -> StandardizeConfig:
        """Get configuration for standardizing reference data."""
        return StandardizeConfig(
            standardize_column_names=StandardizeColumnNamesConfig(),
            standardize_timestamp=StandardizeTimestampConfig(),
            convert_units=self._get_convert_units_config(),
        )

    def _get_filter_by_time_config(self) -> FilterByTimeConfig:
        """Get configuration for filtering reference data by time."""
        return FilterByTimeConfig(
            time_col="Time",
            start_time=self.start_time,
            end_time=self.stop_time,
        )

    def get_filter_config(self) -> FilterConfig:
        """Get configuration for filtering reference data."""
        return FilterConfig(
            filter_by_time=self._get_filter_by_time_config(),
        )

    def _get_calculate_flow_rate_config(self) -> CalculateFlowRateConfig:
        """Get configuration for calculating flow rate."""
        return CalculateFlowRateConfig(
            volume_columns=self._convert_config()[2],
        )

    def get_transform_config(self) -> TransformConfig:
        """Get configuration for transforming reference data."""
        return TransformConfig(
            calculate_flow_rate=self._get_calculate_flow_rate_config(),
        )

    def get_group_config(self) -> GroupConfig:
        """Get configuration for grouping reference data."""
        return GroupConfig()

    def get_cleaned_reference_output_config(self) -> CleanedReferenceOutputConfig:
        """Get configuration for the final output of the reference pipeline."""
        return CleanedReferenceOutputConfig(file_extension="csv", save_misc=False)
