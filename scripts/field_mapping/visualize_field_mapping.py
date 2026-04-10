#!/usr/bin/env python3
"""
Visualize oil field setup showing well-to-separator connections using ASCII graphics.

Wells are displayed on the left side, separators on the right side, with connecting
lines showing the relationships defined in the mapping configuration.


uv run python scripts/field_mapping/visualize_field_mapping.py <path to yaml> --width 200
uv run python scripts/field_mapping/visualize_field_mapping.py data/results/XTO_muller/mapping.yaml
                                    --width 200



"""

from pathlib import Path

import typer
import yaml

from flowanalyzer.reference.core.field import (
    create_visualization,
    load_field_mapping,
)

app = typer.Typer(help="Visualize oil field well-to-separator connections.")


@app.command()
def visualize(
    mapping_file: Path = typer.Argument(
        ...,
        help="Path to the mapping YAML file",
        exists=True,
        dir_okay=False,
        resolve_path=True,
    ),
    width: int = typer.Option(
        100,
        "--width",
        "-w",
        help="Total width of the visualization in characters",
        min=60,
        max=200,
    ),
    unicode: bool = typer.Option(
        False,
        "--unicode",
        "-u",
        help="Use Unicode box-drawing characters instead of ASCII",
    ),
) -> None:
    """Visualize oil field setup showing well-to-separator connections.

    Loads a mapping YAML file and displays wells on the left connected to
    separators on the right using ASCII/Unicode line drawing.
    """
    try:
        # Load field mapping
        field_mapping = load_field_mapping(mapping_file)

        # Create visualization
        visualization = create_visualization(
            field_mapping=field_mapping,
            width=width,
            use_unicode=unicode,
        )

        # Display result
        typer.echo(visualization)

    except FileNotFoundError as error:
        typer.secho(f"Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error
    except yaml.YAMLError as error:
        typer.secho(f"YAML Error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error
    except Exception as error:
        typer.secho(f"Unexpected error: {error}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from error


if __name__ == "__main__":
    app()
