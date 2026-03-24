"""Module to define data classes for field mapping configuration, including well and
separator mappings."""

import logging

from flowanalyzer.reference.core.schema import (
    FIELD_ID_COLUMN,
    FIELD_NAME_COLUMN,
    PHASE_LIST,
    TENANT_ID_COLUMN,
    WELL_PRESSURES,
)


class WellMapping:
    """Class to represent the well mapping configuration, including name, partial name, units,
    and columns.

    Attributes:
        name: Name of the well
        partial_name: Partial name of the well
        units: Dictionary of units for the well
        columns: List of columns for the well
    """

    name: str
    partial_name: str
    units: dict[str, str]
    columns: list[str]
    single_line: bool = False
    separator_scheduling: list[dict[str, str]]
    pressure_columns: dict[str, str]
    pressure_units: dict[str, str]
    injection_rate_column: dict[str, str]
    injection_rate_unit: dict[str, str]
    injection_volume_column: dict[str, str]
    injection_volume_unit: dict[str, str]

    def __init__(self, mapping: dict[str, any]):
        """Initialize WellMapping from configuration dictionary.

        Args:
            mapping: Configuration dictionary containing well properties.
        """
        self.name = mapping.get("name", "")
        self.partial_name = mapping.get("partial_name", "")
        self.units = {key: unit for key, unit in mapping.items() if key.endswith("_unit")}
        self.separator_scheduling = mapping.get("separator_scheduling", [])
        self.pressure_columns = {
            key: column
            for key, column in mapping.items()
            if key in WELL_PRESSURES and key.endswith("_column")
        }
        self.pressure_units = {
            key: unit
            for key, unit in mapping.items()
            if key in WELL_PRESSURES and key.endswith("_unit")
        }
        self.injection_rate_column = mapping.get("injection_rate_column", "")
        self.injection_rate_unit = mapping.get("injection_rate_unit", "")
        self.injection_volume_column = mapping.get("injection_volume_column", "")
        self.injection_volume_unit = mapping.get("injection_volume_unit", "")
        self.columns = [column for key, column in mapping.items() if key.endswith("_column")]
        for sep_dict in self.separator_scheduling:
            if sep_dict.get("scheduling_column"):
                self.columns.append(sep_dict["scheduling_column"])


class SeparatorMapping:
    """Class to represent the separator mapping configuration, including name, partial name, units,
    and columns.

    Attributes:
        name: Name of the separator
        partial_name: Partial name of the separator
        units: Dictionary of units for the separator
        columns: List of columns for the separator
    """

    name: str
    partial_name: str
    production_columns: dict[str, str]
    columns: list[str]
    units: dict[str, str]
    gas_pressure_column: str
    gas_temperature_column: str

    def __init__(self, mapping: dict[str, any]):
        """Initialize SeparatorMapping from configuration dictionary.

        Args:
            mapping: Configuration dictionary containing separator properties.
        """
        self.name = mapping.get("name", "")
        self.partial_name = mapping.get("partial_name", "")
        self.units = {key: unit for key, unit in mapping.items() if key.endswith("_unit")}
        self.columns = [column for key, column in mapping.items() if key.endswith("_column")]
        self.production_columns = {
            phase: mapping.get(f"{phase}_column", "") for phase in PHASE_LIST
        }
        self.gas_pressure_column = mapping.get("gas_press_column")
        self.gas_pressure_unit = mapping.get("gas_press_unit")
        self.gas_temperature_column = mapping.get("gas_temp_column")
        self.gas_temperature_unit = mapping.get("gas_temp_unit")


class FieldMapping:
    """Class to represent the field mapping configuration, including tenant ID, field name,
    field ID, timestamps column, wells, and columns.

     Attributes:
         tenant_id: Identifier for the tenant
         field_name: Name of the field
         field_id: Unique identifier for the field
         timestamps_column: Name of the column containing timestamps
         wells: List of WellMapping objects representing well mappings
         separators: List of SeparatorMapping objects representing separator mappings
         columns: List of column mappings extracted from the mapping data
    """

    tenant_id: str
    field_name: str
    field_id: str
    timestamps_column: str
    wells: dict[str, WellMapping]
    separators: dict[str, SeparatorMapping]
    columns: list[str]

    def __init__(self, mapping: dict[str, any]):
        """Initialize FieldMapping from configuration dictionary.

        Args:
            mapping: Configuration dictionary containing field properties.
        """
        self.tenant_id = mapping.get(TENANT_ID_COLUMN, "")
        self.field_name = mapping.get(FIELD_NAME_COLUMN, "")
        self.field_id = mapping.get(FIELD_ID_COLUMN, "")
        self.timestamps_column = mapping.get("timestamps_column", "")
        self.wells = {
            well_dict["name"]: WellMapping(well_dict) for well_dict in mapping.get("wells", [])
        }
        self.separators = {
            separator_dict["name"]: SeparatorMapping(separator_dict)
            for separator_dict in mapping.get("separators", [])
        }

        self.columns = [column for key, column in mapping.items() if key.endswith("_column")]
        for well in self.wells.values():
            self.columns.extend(well.columns)
        for separator in self.separators.values():
            self.columns.extend(separator.columns)

    def get_production_units(self, logger: logging.Logger) -> dict[str, str]:
        """Get the production units for oil, water, and gas."""
        units = {}
        for separator in self.separators.values():
            for prod_type in PHASE_LIST:
                unit_key = f"{prod_type}_unit"
                if prod_type in units:
                    if (
                        unit_key in separator.units
                        and separator.units[unit_key] != units[prod_type]
                    ):
                        logger.warning(
                            f"Conflicting units for {prod_type} found in separator "
                            f"{separator.name}. Existing unit: {units[prod_type]}, "
                            f"New unit: {separator.units[unit_key]}. "
                            f"Keeping existing unit."
                        )

                elif unit_key in separator.units:
                    units[prod_type] = separator.units[unit_key]
                else:
                    logger.warning(
                        f"Unit for {prod_type} not found for separator {separator.name}."
                    )

        if not units:
            logger.warning("No production units found in field mapping.")
        if "oil" not in units:
            logger.warning("Oil production unit not found in field mapping.")
        if "water" not in units:
            logger.warning("Water production unit not found in field mapping.")
        if "gas" not in units:
            logger.warning("Gas production unit not found in field mapping.")

        return units
