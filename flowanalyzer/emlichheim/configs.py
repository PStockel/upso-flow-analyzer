"""Configs for Emlichheim doppler calculation pipeline."""

from dagster import Config


class ModelConfig(Config):
    """Configuration for loading the Emlichheim transfer function model."""

    registered_model_name: str = "hf-emlichheimnoisecleaning-Ptn0012-EM71"
    run_id: str = ""
    version: int = 0
    alias: str = "champion"


class ProcessingConfig(Config):
    """Configuration for processing Emlichheim sensor data."""

    batch_size: int = 10  # Number of samples to process in one batch
