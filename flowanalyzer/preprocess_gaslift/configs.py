"""This module defines configuration classes for preprocessing reference data."""

from dagster import Config
from pydantic import Field


class LoadRawGasliftConfig(Config):
    """Configuration class for loading selected data from raw reference files."""

    filter_string: str = "Foster"
    file_extension: str = "csv"
    header: list[int] | None = Field(default_factory=lambda: [0])
    time_column: int = 0
    gaslift_columns: list[int] = Field(
        ..., description="Indices of gaslift columns (e.g., [1, 2, 3])."
    )
