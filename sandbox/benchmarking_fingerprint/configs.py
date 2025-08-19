"""Configurations for the benchmark model assets and operations."""

from dagster import Config


class ModelBenchmarkingConfig(Config):
    """
    Configuration for the model benchmarking asset.
    """

    # Allowed time difference in seconds
    allowed_delta: float = 1000
    standardize_pca: bool = False


class AggregateEmbeddingsConfig(Config):
    """
    Configuration for the embedding aggregation.
    """
