"""Configurations for the benchmark model assets and operations."""

from dataclasses import dataclass

import pandas as pd
from dagster import Config
from pydantic import Field


class LoadEmatSensorDataConfig(Config):
    """Configuration for loading EMAT sensor data files."""

    start_time: str = "2025-07-01 00:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-07-01 03:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    filter_string: str = "mux_config"
    file_extension: str = ".hdf5"
    measurements_to_load: list[str] = [  # noqa: RUF012
        "04F_04F_00",
        "03F_03F_00",
        "02F_02F_00",
        "01F_01F_00",
        "00F_00F_00",
        "04F_12B_00",
        "03F_11B_00",
        "02F_10B_00",
        "01F_09B_00",
        "00F_08B_00",
        "07F_11B_00",
        "11B_07F_00",
        "02F_14B_00",
        "14B_02F_00",
        "06F_10B_00",
        "10B_02F_00",
    ]


class LoadEmbeddingsConfig(Config):
    """
    Configuration for the embedding loading.
    """

    start_time: str = "2025-07-01 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-07-16 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    file_extension: str = ".hdf5"
    filter_string: str = "mux_config"
    use_full_embeddings: bool = True


class RawReferenceGroupConfig(Config):
    """
    Configuration for reference data column groups.
    """

    column_indices: set[int] | None = None
    unit: str | None = None


class LoadRawReferencesConfig(Config):
    """
    Configuration for the reference loading.
    """

    filter_str: str | None = None
    file_extension: str = ".csv"
    header: list[int] | None = Field(default_factory=lambda: [0])
    column_groups: dict[str, RawReferenceGroupConfig] | None = None
    extract_misc: bool = False


@dataclass
class ReferenceDataGroup:
    """
    Configuration for a group of reference data.
    """

    data: pd.DataFrame
    unit: str | None = None


class LoadReferencesConfig(Config):
    """
    Configuration for the reference loading.
    """

    filter_str: str | None = None
    file_extension: str = ".csv"
