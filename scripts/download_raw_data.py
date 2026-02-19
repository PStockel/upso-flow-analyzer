#!/usr/bin/env python3
"""
Download sensor data files from Azure Blob Storage for a specific day.

This script downloads all HDF5 files matching a specific date pattern from Azure
to a local directory for faster local development.

Requirements:
    - Azure credentials configured (via Azure CLI)
"""

import os
from datetime import datetime

import typer
from dotenv import load_dotenv
from pydantic import BaseModel, computed_field

from flowanalyzer.datastorage.datastoragefactory import create_data_storage


class DatedFile(BaseModel):
    """
    Represents a file with an associated date extracted from its filename.
    """

    filepath: str  # Full path including subdirectories

    @computed_field
    @property
    def date(self) -> datetime:
        """Extract date from filename assuming format includes YYYYMMDD."""
        # Extract just the filename part for date parsing
        filename = self.filepath.split("/")[-1]
        return datetime.strptime(filename.split("_")[-3], "%Y%m%d")


# Load environment variables from .env file
load_dotenv()

app = typer.Typer(help="Download sensor data files for a specific date range.")


def format_size(size_bytes: int) -> str:
    """Format byte size to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024.0:  # noqa: PLR2004
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def timeit(func):
    """Decorator to time functions."""

    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        result = func(*args, **kwargs)
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        typer.echo(f"⏱️  Completed {func.__name__}(*{args},**{kwargs}) in {duration:.2f} seconds")
        return result

    return wrapper


@app.command()
def download(  # noqa
    start_date: datetime = typer.Argument(
        ...,
        help="Start Date to download data for (format: YYYY-MM-DD, e.g., 2024-03-15)",
    ),
    end_date: datetime = typer.Argument(
        ...,
        help="End Date to download data for (format: YYYY-MM-DD, e.g., 2024-03-15)",
    ),
    dest: str = typer.Option(
        "./data/raw_data",
        "--dest",
        "-d",
        help="Output directory for downloaded files",
    ),
    source: str = typer.Option(
        None,
        "--source",
        "-s",
        help="Source Azure path (default: from INPUT_DATA_LOCATION env var)",
    ),
    filter_str: str = typer.Option(
        "",
        "--filter",
        "-f",
        help="Additional filter string to match in filenames",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        "-n",
        help="Show what would be downloaded without actually downloading",
    ),
    extension: str = typer.Option(
        ".hdf5",
        "--extension",
        "-x",
        help="File extension to filter",
    ),
    max_files: int = typer.Option(
        None,
        "--max-files",
        "-m",
        help="Maximum number of files to download (downloads first n files if specified)",
    ),
):
    """
    Download sensor data files for a specific date range from Azure Blob Storage.

    The script will:
    1. Connect to source storage (Azure or local) using path from .env or --source
    2. Scan recursively for files matching the specified date range and filter criteria
    3. Download matching files to the local destination directory
    4. Preserve full subdirectory structure during download

    Args:
        start_date: Start date for files to download (format: YYYY-MM-DD, e.g., 2024-03-15)
        end_date: End date for files to download (format: YYYY-MM-DD, e.g., 2024-03-15)
        dest: Local output directory for downloaded files
        source: Source path (overrides INPUT_DATA_LOCATION env var)
        filter_str: Additional substring filter for filenames
        dry_run: Preview files without downloading
        extension: File extension to filter (default: .hdf5)
        max_files: Maximum number of files to download (optional)

    Example:
    $ uv run scripts/download_raw_data.py 2025-12-16 2025-12-17 \
        --source az://iothub/rofm-n01-0012/wf/Harbour_EM71_Doppler \
        --dest ./data/raw_data
    """
    # Import here to avoid issues if packages not installed

    # Determine source location
    source_path = source or os.getenv("INPUT_DATA_LOCATION")

    if not source_path:
        typer.secho(
            "❌ Error: No source path specified."
            " Either use --source or set INPUT_DATA_LOCATION in .env",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    typer.echo(
        f"📅 Downloading data between {typer.style(start_date, fg=typer.colors.CYAN, bold=True)} "
        f"and {typer.style(end_date, fg=typer.colors.CYAN, bold=True)}"
    )
    typer.echo(f"📦 Source: {source_path}")
    typer.echo(f"💾 Destination: {dest}")
    typer.echo(f"🔍 Filter: '{filter_str}'")
    typer.echo(f"📄 Extension: '{extension}'")
    typer.echo(f"🔢 Max files: {max_files if max_files is not None else 'No limit'}")
    typer.echo()
    # Create storage instances
    try:
        source_storage = timeit(create_data_storage)(path=source_path)
        dest_storage = timeit(create_data_storage)(dest)
    except Exception as e:
        typer.secho(f"❌ Error creating storage: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    # Use collect_sensor_files to get files matching the date range
    typer.echo("🔍 Scanning for files...")

    try:
        # Collect sensor files using the proper function
        # ls(recursive=True) returns full paths including subdirectory structure
        sensor_files = [
            DatedFile(filepath=f)
            for f in timeit(source_storage.ls)(recursive=True)
            if f.endswith(extension) and filter_str in f
        ]

        matching_files = [
            sf for sf in sensor_files if start_date.date() <= sf.date.date() <= end_date.date()
        ]

        typer.echo(f"🔍 Found {len(matching_files)} files in total.")

        # Limit number of files if max_files is specified
        if max_files is not None and max_files > 0:
            matching_files = matching_files[:max_files]

            typer.echo(f"🔍 Limiting to first {max_files} files.")

    except FileNotFoundError as e:
        typer.secho(f"⚠️  {e}", fg=typer.colors.YELLOW)
        raise typer.Exit(0)
    except Exception as e:
        typer.secho(f"❌ Error scanning files: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    typer.secho(f"✓ Found {len(matching_files)} matching files", fg=typer.colors.GREEN)
    typer.echo()

    # Display files and calculate total size
    if dry_run:
        typer.echo("Dry run mode - would download:")
        for i, file in enumerate(matching_files, 1):
            typer.echo(f"  [{i:3d}] {file.filepath}")
        typer.echo()
        typer.echo(f"Total files: {len(matching_files)}")
        typer.secho(
            "Run without --dry-run to actually download these files.", fg=typer.colors.YELLOW
        )
        raise typer.Exit(0)

    # Download files
    total_size = 0
    successful = 0
    failed = 0

    with typer.progressbar(
        matching_files,
        label="Downloading files",
        show_pos=True,
        show_percent=True,
    ) as progress:
        for file in progress:
            try:
                # Get file data from source - filepath includes subdirectory structure
                with source_storage.get(file.filepath) as data:
                    file_data = data.read()
                    file_size = len(file_data)

                    # Save to destination - preserves full subdirectory structure
                    dest_storage.put(file.filepath, file_data)

                    total_size += file_size
                    successful += 1

            except Exception as e:
                failed += 1
                typer.secho(f"            ❌ Failed: {file.filepath} - {e}", fg=typer.colors.RED)

    # Summary
    typer.echo()
    typer.echo("=" * 60)
    typer.secho("✓ Download complete!", fg=typer.colors.GREEN, bold=True)
    typer.echo(f"  Successful: {successful}/{len(matching_files)}")
    if failed > 0:
        typer.secho(f"  Failed: {failed}", fg=typer.colors.YELLOW)
    typer.echo(f"  Total size: {format_size(total_size)}")
    typer.echo(f"  Destination: {dest}")
    typer.echo("=" * 60)

    # Update .env suggestion
    if successful > 0:
        typer.echo()
        typer.secho("💡 To use these files, update your .env file:", fg=typer.colors.CYAN)
        typer.echo(f"   INPUT_DATA_LOCATION = {dest}")

    raise typer.Exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    app()
