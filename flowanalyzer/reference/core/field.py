"""Module to define data classes for field mapping configuration, including well and
separator mappings."""

import logging

from flowanalyzer.reference.core.constants import PHASE_LIST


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
    temperature_columns: dict[str, str]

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
            key: column for key, column in mapping.items() if key.endswith("_press_column")
        }
        self.temperature_columns = {
            key: column for key, column in mapping.items() if key.endswith("_temp_column")
        }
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
    oil_column: str
    gas_column: str
    water_column: str
    columns: list[str]
    units: dict[str, str]
    pressure_columns: dict[str, str]
    temperature_columns: dict[str, str]

    def __init__(self, mapping: dict[str, any]):
        """Initialize SeparatorMapping from configuration dictionary.

        Args:
            mapping: Configuration dictionary containing separator properties.
        """
        self.name = mapping.get("name", "")
        self.partial_name = mapping.get("partial_name", "")
        self.units = {key: unit for key, unit in mapping.items() if key.endswith("_unit")}
        self.columns = [column for key, column in mapping.items() if key.endswith("_column")]
        self.oil_column = mapping.get("oil_column", "")
        self.gas_column = mapping.get("gas_column", "")
        self.water_column = mapping.get("water_column", "")
        self.pressure_columns = {
            key: column for key, column in mapping.items() if key.endswith("_press_column")
        }
        self.temperature_columns = {
            key: column for key, column in mapping.items() if key.endswith("_temp_column")
        }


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
        self.tenant_id = mapping.get("tenant_id", "")
        self.field_name = mapping.get("field_name", "")
        self.field_id = mapping.get("field_id", "")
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
