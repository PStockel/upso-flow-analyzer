"""Configurations for the benchmark model assets and operations."""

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


class LoadRawReferencesConfig(Config):
    """
    Configuration for the reference loading.
    """

    filter_str: str | None = None
    file_extension: str = ".csv"
    header: list[int] | None = Field(default_factory=lambda: [0])
    extract_misc: bool = False
    water_data_column: int | None = 1
    water_time_column: int | None = 0
    water_unit: str | None = "bbl"
    oil_data_column: int | None = 2
    oil_time_column: int | None = 0
    oil_unit: str | None = "bbl"
    gas_data_column: int | None = 3
    gas_time_column: int | None = 0
    gas_unit: str | None = "mscf"
    start_time: str | None = None  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str | None = None  # Format: "%Y-%m-%d %H:%M:%S"


class LoadReferencesConfig(Config):
    """
    Configuration for the reference loading.
    """

    filter_str: str | None = None
    file_extension: str = ".csv"
