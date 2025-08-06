"""Model utility functions."""

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.customencoder import CustomAutoEncoder
from flowanalyzer.model.resnetencoder import ResNetAutoEncoder


def get_encoder_from_type(
    encoder_id: str, encoder_type: str, model_storage: DataStorage, **kwargs
) -> BaseAutoEncoder:
    """
    Factory function to get an encoder based on the model type.

    Args:
        encoder_id (str): Unique identifier for the encoder.
        encoder_type (str): Type of the model (e.g. "resnet" or "custom").
        model_storage (DataStorage): Storage instance for the model.
                **kwargs: Additional parameters for custom encoders, such as:
            - input_dim (int): Dimensions of encoder input.
            - hidden_dim (int): Dimensions of hidden layer.
            - encoding_dim (int): Dimensions of encoding.
            - output_dim (int): Dimensions of decoder output.

    Returns:
        Encoder instance corresponding to the model type.
    """

    if encoder_type.lower() == "resnet":
        return ResNetAutoEncoder(
            model_id=encoder_id,
            model_type=encoder_type,
            model_storage=model_storage,
        )

    if encoder_type.lower() == "custom":
        return CustomAutoEncoder(
            model_id=encoder_id,
            model_type=encoder_type,
            model_storage=model_storage,
            input_dim=kwargs["input_dim"],
            hidden_dim=kwargs["hidden_dim"],
            encoding_dim=kwargs["encoding_dim"],
            output_dim=kwargs["output_dim"],
        )

    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
