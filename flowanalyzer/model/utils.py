"""Model utility functions."""

from flowanalyzer.model.baseencoder import BaseEncoder
from flowanalyzer.model.customencoder import CustomAutoEncoder
from flowanalyzer.model.resnetencoder import ResNetAutoEncoder


def get_encoder_from_type(id: str, type: str, model_params: dict) -> BaseEncoder:
    """
    Factory function to get an encoder based on the model type.

    Args:
        id (str): Unique identifier for the encoder.
        type (str): Type of the model (e.g. "resnet" or "custom").

    Returns:
        Encoder instance corresponding to the model type.
    """

    if type.lower() == "resnet":
        return ResNetAutoEncoder(id=id, model_type=type)

    if type.lower() == "custom":
        return CustomAutoEncoder(
            id=id,
            model_type=type,
            input_dim=model_params["input_dim"],
            hidden_dim=model_params["hidden_dim"],
            encoding_dim=model_params["encoding_dim"],
            output_dim=model_params["output_dim"],
        )

    else:
        raise ValueError(f"Unknown encoder type: {type}")
