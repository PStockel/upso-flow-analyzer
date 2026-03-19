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
    provide_liquid_flowrate: bool = False  # Whether to compute and provide liquid flowrate
    pipe_inner_diameter: float = 0.0729  # Inner diameter of the pipe in meters
    liquid_height: float = 0.0729  # Height of the liquid in the pipe in meters
