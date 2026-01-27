"""Configuration classes for export and deployment of trained models."""

from dagster import Config


class ExportConfig(Config):
    """Configuration for exporting trained models."""

    # TODO(Daniel): Current workaround to skip decoder export for
    # some fingerprint models which use additional input for the decoder
    # than just the encoder embedding.
    skip_decoder_export: bool = True


class TorchOnnxArenaConfig(Config):
    """Configuration for hardware benchmarking of deployed models."""

    min_spatial_dimensions: int = 3
    min_4d_dimensions: int = 4
    batch_dimension_count: int = 4


class EmbeddingValidationConfig(Config):
    """Configuration for validating embeddings of deployed models."""

    absolute_tolerance: float = 0.005
