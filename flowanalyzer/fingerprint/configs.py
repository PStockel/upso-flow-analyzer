"""Configs for fingerprint generation of EMAT sensor data."""

from dagster import Config

from flowanalyzer.data.configs import (
    CleaningConfig,
    PreprocessingConfig,
)


class ModelConfig(Config):
    """Configuration class for the encoder."""

    run_id: str = ""
    registered_model_name: str = "bb-pretrainedresnet"
    version: int = 0
    alias: str = "champion"


class PostprocessingConfig(Config):
    """Configuration class for post-processing."""

    fit_postprocessing: bool = True
    reset_parameters: bool = True
    dims_to_keep: int = 100


class FingerprintProcessingConfig(Config):
    """Configuration class for fingerprint post-processing."""

    apply_postprocessing: bool = True
    batch_size: int = 5


class ModelLoggingConfig(Config):
    """Configuration class for logging the model."""

    register_model: bool = False


class FPPreprocessingConfig(PreprocessingConfig):
    """Configuration class for preprocessing EMAT sensor data for FP fitting."""

    interpolate: bool = True
    interpolation_type: str = "nearest"
    reset_parameters: bool = True
    fit_postprocessing: bool = True
    pca_dims_to_keep: int = 100

    def get_cleaning_config(self) -> CleaningConfig:
        """Configuration class for cleaning EMAT sensor data."""
        return CleaningConfig(
            interpolate=self.interpolate, interpolation_type=self.interpolation_type
        )

    def to_dict(self) -> dict:
        """Convert the configuration to a dictionary."""
        return {
            **super().to_dict(),
            "interpolate": self.interpolate,
            "interpolation_type": self.interpolation_type,
            "reset_parameters": self.reset_parameters,
            "fit_postprocessing": self.fit_postprocessing,
            "pca_dims_to_keep": self.pca_dims_to_keep,
        }
