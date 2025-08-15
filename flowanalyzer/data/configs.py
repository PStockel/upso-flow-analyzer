"""Configurations for the benchmark model assets and operations."""

from dagster import Config


class LoadEmbeddingsConfig(Config):
    """
    Configuration for the model benchmarking asset.
    """

    start_time: str = "2025-06-11 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-06-11 18:30:00"  # Format: "%Y-%m-%d %H:%M:%S"
    file_extension: str = ".hdf5"
    filter_string: str = "mux_config"
    use_full_embeddings: bool = False


class LoadReferencesConfig(Config):
    """
    Configuration for the model benchmarking asset.
    """

    reference_file_pattern: str = "gaslift"
