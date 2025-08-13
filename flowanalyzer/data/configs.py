"""Configurations for the benchmark model assets and operations."""

from dagster import Config


class LoadEmbeddingsConfig(Config):
    """
    Configuration for the model benchmarking asset.
    """

    start_time: str = "2025-06-11 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-06-11 18:30:00"  # Format: "%Y-%m-%d %H:%M:%S"
    config_type: str = "single_state"
    file_extension: str = ".hdf5"
    use_full_embeddings: bool = True


class LoadReferencesConfig(Config):
    """
    Configuration for the model benchmarking asset.
    """

    start_time: str = "2025-06-11 12:00:00"  # Format: "%Y-%m-%d %H:%M:%S"
    stop_time: str = "2025-06-11 18:30:00"  # Format: "%Y-%m-%d %H:%M:%S"

    reference_file_pattern: str = "gaslift"
