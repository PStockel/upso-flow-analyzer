"""Model utility functions."""

from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.customencoder import CustomAutoEncoder
from flowanalyzer.model.resnetencoder import ResNetAutoEncoder
from flowanalyzer.utils.filenames import Filenames


def get_encoder_from_type(encoder_id: str, encoder_type: str, **kwargs) -> BaseAutoEncoder:
    """
    Factory function to get an encoder based on the model type.

    Args:
        encoder_id (str): Unique identifier for the encoder.
        encoder_type (str): Type of the model (e.g. "resnet" or "custom").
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
            id=encoder_id,
            model_type=encoder_type,
            # TODO: replace with data access
            encoder_weights_path=f"./data/models/{encoder_id}/{Filenames.encoder_weights}",
            decoder_weights_path=None,
        )

    if encoder_type.lower() == "custom":
        return CustomAutoEncoder(
            id=encoder_id,
            model_type=encoder_type,
            encoder_weights_path=f"./data/models/{encoder_id}/{Filenames.encoder_weights}",
            decoder_weights_path=f"./data/models/{encoder_id}/{Filenames.decoder_weights}",
            input_dim=kwargs["input_dim"],
            hidden_dim=kwargs["hidden_dim"],
            encoding_dim=kwargs["encoding_dim"],
            output_dim=kwargs["output_dim"],
        )

    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")
