"""Module to define data classes for field mapping configuration, including well and
separator mappings."""

import logging
from pathlib import Path

import yaml

from flowanalyzer.reference.core.schema import (
    FIELD_ID_COLUMN,
    FIELD_NAME_COLUMN,
    PHASE_LIST,
    TENANT_ID_COLUMN,
)


class WellMapping:
    """Class to represent the well mapping configuration, including name, partial name, units,
    and columns.

    Attributes:
        name: Name of the well
        partial_name: Partial name of the well
        units: Dictionary of units for the well
        columns: List of columns for the well
        separator_scheduling: List of dictionaries containing separator scheduling information for
            the well
        pressure_columns: Dictionary mapping pressure types to their respective column names
        pressure_units: Dictionary mapping pressure types to their respective units
        injection_rate_column: Name of the column containing injection rate data
        injection_rate_unit: Unit of the injection rate data
        injection_volume_column: Name of the column containing injection volume data
        injection_volume_unit: Unit of the injection volume data
    """

    name: str
    partial_name: str
    units: dict[str, str]
    columns: list[str]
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
            if "press" in key and key.endswith("_column")
        }
        self.pressure_units = {
            key: unit for key, unit in mapping.items() if "press" in key and key.endswith("_unit")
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
        production_columns: Dictionary mapping phase names to their respective production column
            names
        gas_pressure_column: Name of the column containing gas pressure data
        gas_pressure_unit: Unit of the gas pressure data
        gas_temperature_column: Name of the column containing gas temperature data
        gas_temperature_unit: Unit of the gas temperature data
    """

    name: str
    partial_name: str
    production_columns: dict[str, str]
    columns: list[str]
    units: dict[str, str]
    gas_pressure_column: str
    gas_temperature_column: str
    gas_pressure_unit: str
    gas_temperature_unit: str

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
        if not mapping:
            self.tenant_id = ""
            self.field_name = ""
            self.field_id = ""
            self.timestamps_column = ""
            self.wells = {}
            self.separators = {}
            self.columns = []
        else:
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
        """Get the production units for oil, water, and gas.

        Args:
            logger: Logger for logging warnings if production units are missing or conflicting.

        Returns:
            Dictionary mapping phase names ("oil", "water", "gas") to their respective production
                units

        """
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


# Utility functions for field mapping


def load_field_mapping(yaml_path: Path) -> FieldMapping:
    """Load and parse field mapping from YAML file.

    Args:
        yaml_path: Path to the mapping YAML file.

    Returns:
        FieldMapping object containing parsed configuration.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        yaml.YAMLError: If the YAML file is malformed.
    """
    if not yaml_path.exists():
        raise FileNotFoundError(f"Mapping file not found: {yaml_path}")

    try:
        with open(yaml_path, encoding="utf-8") as file:
            mapping_dict = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise yaml.YAMLError(f"Failed to parse YAML file: {yaml_path}") from error

    return FieldMapping(mapping_dict)


def create_visualization(  # noqa: C901, PLR0912, PLR0915
    field_mapping: FieldMapping,
    width: int = 100,
    use_unicode: bool = False,
) -> str:
    """Create ASCII visualization of field setup with well-to-separator connections.

    Args:
        field_mapping: FieldMapping object containing field configuration.
        width: Total width of the visualization in characters.
        use_unicode: If True, use Unicode box-drawing characters; otherwise use ASCII.

    Returns:
        String containing the complete ASCII visualization.
    """
    if use_unicode:
        h_line = "─"
        v_line = "│"
        junction_left = "├"
        junction_right = "┤"
        corner = "┼"
    else:
        h_line = "-"
        v_line = "|"
        junction_left = "+"
        junction_right = "+"
        corner = "x"

    # Get wells and separators
    wells = list(field_mapping.wells.values())
    separators = list(field_mapping.separators.values())

    # Calculate maximum name lengths for alignment
    max_well_name = max(len(well.name) for well in wells) if wells else 20
    max_sep_name = max(len(sep.name) for sep in separators) if separators else 20

    # Calculate column positions
    well_col = 2
    well_end_col = well_col + max_well_name + 2

    # Calculate how many separator columns we can fit
    available_width = width - well_end_col - 10
    sep_column_width = max_sep_name + 6
    num_sep_columns = max(1, min(len(separators), available_width // sep_column_width))
    seps_per_column = (len(separators) + num_sep_columns - 1) // num_sep_columns

    # Calculate vertical positions
    well_spacing = 2
    sep_spacing = 2
    separator_start_row = 2

    # Estimate routing area width
    num_connections_est = len(wells) * 2
    routing_col_spacing = 2
    routing_area_width = num_connections_est * routing_col_spacing + 10
    sep_start_position = well_end_col + routing_area_width

    # Calculate separator columns
    available_width = width - sep_start_position - 10
    sep_column_width = max_sep_name + 6
    num_sep_columns = max(1, min(len(separators), available_width // sep_column_width))
    seps_per_column = (len(separators) + num_sep_columns - 1) // num_sep_columns

    # Position separators in a grid layout
    sep_positions = {}
    sep_columns = {}
    for i, sep in enumerate(separators):
        col_index = i // seps_per_column
        row_in_col = i % seps_per_column
        sep_positions[sep.name] = separator_start_row + row_in_col * sep_spacing
        sep_col_start = sep_start_position + (col_index * sep_column_width)
        sep_columns[sep.name] = sep_col_start

    # Calculate maximum separator row to ensure wells start below all separators
    max_sep_row = max(sep_positions.values()) if sep_positions else separator_start_row
    well_start_row = max_sep_row + 3

    # Position wells
    well_positions = {well.name: well_start_row + i * well_spacing for i, well in enumerate(wells)}

    # Calculate total height
    max_well_row = max(well_positions.values()) if well_positions else 2
    max_sep_row = max(sep_positions.values()) if sep_positions else 2
    total_height = max(max_well_row, max_sep_row) + 3

    # Initialize grid
    grid = [[" " for _ in range(width)] for _ in range(total_height)]

    # Build connection map
    connections = []
    for well in wells:
        well_row = well_positions[well.name]
        if well.separator_scheduling:
            for sep_schedule in well.separator_scheduling:
                sep_name = sep_schedule.get("separator_name", "")

                # Only draw connections that are actually configured:
                # - Has a scheduling_column defined (scheduled connection)
                # - OR has fixed_scheduling set to "True" (always-on connection)
                scheduling_column = sep_schedule.get("scheduling_column", "")
                fixed_scheduling = sep_schedule.get("fixed_scheduling", "")

                is_configured = bool(scheduling_column) or fixed_scheduling == "True"

                if not is_configured:
                    # Skip placeholder entries with no configuration
                    continue

                if sep_name in field_mapping.separators:
                    if sep_name not in sep_positions:
                        continue
                    sep_row = sep_positions[sep_name]
                    sep_col_start = sep_columns[sep_name]
                    connections.append(
                        {
                            "well": well.name,
                            "well_row": well_row,
                            "separator": sep_name,
                            "sep_row": sep_row,
                            "sep_col": sep_col_start,
                        }
                    )

    connections.sort(key=lambda c: (c["well_row"], c["sep_col"]))

    # Draw header
    tenant_info = field_mapping.tenant_id or "N/A"
    header_text = f"Field: {field_mapping.field_name} (Tenant ID: {tenant_info})"
    for i, char in enumerate(header_text[: width - 4]):
        grid[0][2 + i] = char

    # Draw wells
    for well in wells:
        row = well_positions[well.name]
        well_label = f"[{well.name}]"
        for i, char in enumerate(well_label):
            if well_col + i < well_end_col:
                grid[row][well_col + i] = char
        grid[row][well_end_col] = junction_left

    # Draw separators
    for sep in separators:
        row = sep_positions[sep.name]
        sep_col_start = sep_columns[sep.name]
        sep_label = f"[{sep.name}]"
        for i, char in enumerate(sep_label):
            col = sep_col_start + 2 + i
            if col < width:
                grid[row][col] = char
        if sep_col_start < width:
            grid[row][sep_col_start] = junction_right

    # Draw vertical lines for separator columns
    for sep in separators:
        sep_row = sep_positions[sep.name]
        sep_col = sep_columns[sep.name]
        for row in range(sep_row + 1, total_height):
            if grid[row][sep_col] == " ":
                grid[row][sep_col] = v_line

    # Mark connection points
    for conn in connections:
        well_row = conn["well_row"]
        sep_col = conn["sep_col"]
        if grid[well_row][sep_col] == v_line:
            grid[well_row][sep_col] = corner

    # Draw horizontal connection lines
    for conn in connections:
        well_row = conn["well_row"]
        sep_col = conn["sep_col"]
        for col in range(well_end_col + 1, sep_col):
            if grid[well_row][col] == " ":
                grid[well_row][col] = h_line

    # Mark unconnected wells
    for well in wells:
        if not well.separator_scheduling or all(
            sched.get("separator_name", "") not in sep_positions
            for sched in well.separator_scheduling
        ):
            well_row = well_positions[well.name]
            unconnected_label = " (no connection)"
            for i, char in enumerate(unconnected_label):
                col = well_end_col + 2 + i
                if col < width and grid[well_row][col] == " ":
                    grid[well_row][col] = char

    # Convert grid to string
    output_lines = ["".join(row).rstrip() for row in grid]
    output_lines.append("")
    output_lines.append("Legend:")
    output_lines.append("  x = Connection point (well connected to separator)")

    return "\n".join(output_lines)
