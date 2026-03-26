#!/usr/bin/env python3
"""
Initialize an empty field mapping YAML file template.

This script generates a template YAML file for field mapping configuration,
with the specified number of wells and separators.

Requirements:
    - typer for CLI interface
    - pyyaml for YAML generation
"""

from pathlib import Path

import typer
import yaml

from flowanalyzer.reference.core.field import FieldMapping, create_visualization
from flowanalyzer.reference.core.schema import (
    FIXED_SCHEDULE_COLUMN,
    SEPARATOR_NAME_COLUMN,
    WELL_SCHEDULING_COLUMN,
)

app = typer.Typer(help="Initialize field mapping YAML configuration template.")


def create_empty_well(well_number: int) -> dict:
    """
    Create an empty well configuration template.

    Args:
        well_number: Sequential well number for naming
        test_separator_name: Name of test separator (optional)

    Returns:
        Dictionary containing empty well configuration structure
    """
    separator_scheduling = []

    # Add test separator if provided (for multiple separator setups)

    separator_scheduling.append(
        {
            SEPARATOR_NAME_COLUMN: "",
            WELL_SCHEDULING_COLUMN: "",
        }
    )

    # Always add Bulk_Separator with fixed scheduling
    separator_scheduling.append(
        {
            SEPARATOR_NAME_COLUMN: "Bulk_Separator",
            FIXED_SCHEDULE_COLUMN: "True",
        }
    )

    return {
        "name": f"Well_{well_number}",
        "partial_name": f"{well_number}",
        "well_id": "",
        "separator_scheduling": separator_scheduling,
        "casing_press_column": "",
        "casing_press_unit": "psig",
        "tubing_press_column": "",
        "tubing_press_unit": "psig",
        "downhole_press_column": "",
        "downhole_press_unit": "psig",
        "flowline_press_column": "",
        "flowline_press_unit": "psig",
        "injection_rate_column": "",
        "injection_rate_unit": "",
    }


def create_empty_separator(separator_name: str) -> dict:
    """
    Create an empty separator configuration template.

    Args:
        separator_name: Name of the separator

    Returns:
        Dictionary containing empty separator configuration structure
    """
    return {
        "name": separator_name,
        "partial_name": separator_name,
        "oil_column": "",
        "gas_column": "",
        "water_column": "",
        "oil_unit": "bbl",
        "gas_unit": "mcf",
        "water_unit": "bbl",
        "gas_press_column": "",
        "gas_press_unit": "psig",
        "gas_temp_column": "",
        "gas_temp_unit": "degF",
    }


@app.command()
def init(  # noqa: PLR0915
    num_wells: int | None = typer.Argument(
        None,
        help="Number of wells to include in the mapping template (will prompt if not provided)",
    ),
    num_separators: int | None = typer.Argument(
        None,
        help="Number of separators (will prompt if not provided)",
    ),
    output: str = typer.Option(
        "./mapping.yaml",
        "--output",
        "-o",
        help="Output path for the generated YAML file",
    ),
    tenant_name: str = typer.Option(
        "",
        "--tenant-name",
        "-t",
        help="Tenant name for the field mapping",
    ),
    field_name: str = typer.Option(
        "",
        "--field-name",
        "-f",
        help="Field name for the field mapping",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite existing file if it exists",
    ),
):
    """
    Initialize an empty field mapping YAML template.

    The script generates a YAML file with placeholder values that can be filled in
    with actual field mapping data. If num_wells or num_separators are not provided
    as arguments, the script will prompt for them interactively.

    Args:
        num_wells: Number of wells (optional, prompts if not provided)
        num_separators: Number of separators (optional, prompts if not provided)
        output: Output file path for the generated YAML
        tenant_name: Optional tenant name (defaults to empty string if not provided)
        field_name: Optional field name (defaults to empty string if not provided)
        force: Whether to overwrite existing file

    Example:
        $ uv run python scripts/field_mapping/init_field_mapping.py \\
            --output ./data/results/MyField/mapping.yaml \\
            --tenant-name "XTO" \\
            --field-name "MyField"

        Or with explicit counts:
        $ uv run python scripts/field_mapping/init_field_mapping.py 10 5 \\
            --output ./data/results/MyField/mapping.yaml
    """
    # Prompt for num_wells if not provided
    if num_wells is None:
        num_wells = typer.prompt(
            "Number of wells",
            type=int,
            default=1,
        )

    # Prompt for num_separators if not provided
    if num_separators is None:
        num_separators = typer.prompt(
            "Number of separators",
            type=int,
            default=1,
        )

    # Validate inputs
    if num_wells < 1:
        typer.secho(
            "❌ Error: Number of wells must be at least 1",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    if num_separators < 1:
        typer.secho(
            "❌ Error: Number of separators must be at least 1",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    output_path = Path(output)

    # Check if file exists
    if output_path.exists() and not force:
        typer.secho(
            f"❌ Error: File already exists: {output_path}",
            fg=typer.colors.RED,
            err=True,
        )
        typer.echo("Use --force to overwrite existing file.")
        raise typer.Exit(1)

    # Generate configuration structure
    typer.echo(
        f"🏗️  Generating field mapping template with "
        f"{typer.style(str(num_wells), fg=typer.colors.CYAN, bold=True)} wells and "
        f"{typer.style(str(num_separators), fg=typer.colors.CYAN, bold=True)} separators..."
    )

    # Build separator list: Separator_1, Separator_2 first, then Bulk_Separator
    separator_names = []
    if num_separators > 1:
        # Add test separators (Separator_1, Separator_2, etc.)
        separator_names.extend([f"Separator_{i}" for i in range(1, num_separators)])
    # Always add Bulk_Separator last
    separator_names.append("Bulk_Separator")

    config = {
        "tenant_name": tenant_name,
        "tenant_id": "",
        "field_name": field_name,
        "field_id": "",
        "timestamps_column": "timestamp",
        "wells": [create_empty_well(i + 1) for i in range(num_wells)],
        "separators": [create_empty_separator(name) for name in separator_names],
    }

    # Create output directory if it doesn't exist
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        typer.secho(
            f"❌ Error creating output directory: {e}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    # Write YAML file
    try:
        with output_path.open("w") as f:
            yaml.dump(
                config,
                f,
                default_flow_style=False,
                sort_keys=False,
                allow_unicode=True,
            )

        typer.secho("✓ Field mapping template created successfully!", fg=typer.colors.GREEN)
        typer.echo(f"📄 Output file: {output_path.absolute()}")
        typer.echo()

        # Visualize the created field mapping
        typer.secho("🎨 Field Visualization:", fg=typer.colors.CYAN, bold=True)
        typer.echo()
        try:
            field_mapping = FieldMapping(config)
            visualization = create_visualization(field_mapping=field_mapping, width=120)
            typer.echo(visualization)
            typer.echo()
        except Exception as viz_error:
            typer.secho(
                f"⚠️  Warning: Could not generate visualization: {viz_error}",
                fg=typer.colors.YELLOW,
            )
            typer.echo()

        typer.secho("📝 Next steps:", fg=typer.colors.CYAN, bold=True)
        typer.echo("   1. Open the generated YAML file")
        typer.echo("   2. Fill in the tenant_id and field_id values")
        typer.echo("   3. Update well names and column mappings")
        typer.echo("   4. Update separator names and column mappings")
        typer.echo("   5. Configure separator scheduling for each well")

    except Exception as e:
        typer.secho(
            f"❌ Error writing YAML file: {e}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    raise typer.Exit(0)


if __name__ == "__main__":
    app()
