"""This module defines configuration classes for preprocessing gaslift data."""

from dagster import Config


class LoadRawGasliftConfig(Config):
    """Configuration class for loading selected data from raw gaslift files."""

    filter_string: str = "Foster"
    file_extension: str = "csv"
    header: list[int] = [0]  # noqa: RUF012
    time_column: int = 0
    gaslift_columns: list[int] = [4, 5, 6]  # noqa: RUF012
