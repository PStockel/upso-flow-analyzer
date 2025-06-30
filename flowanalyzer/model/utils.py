"""Model utility functions."""

from flowanalyzer.model.baseencoder import BaseEncoder
from flowanalyzer.model.resnetencoder import ResNetEncoder


def get_encoder_from_type(id: str, type: str) -> BaseEncoder:
    """
    Factory function to get an encoder based on the model type.

    Args:
        id (str): Unique identifier for the encoder.
        type (str): Type of the model (e.g., "resnet").
        weights_path (str): Path to the weights file. If None, default weights are used.

    Returns:
        Encoder instance corresponding to the model type.
    """

    if type.lower() == "resnet":
        return ResNetEncoder(id=id, model_type=type)
    else:
        raise ValueError(f"Unknown encoder type: {type}")
