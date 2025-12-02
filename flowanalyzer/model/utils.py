"""Model utility functions."""

from typing import Optional

from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.customencoder import CustomAutoEncoder
from flowanalyzer.model.resnetencoder import ResNetAutoEncoder

ENCODER_CLASSES = {
    "customautoencoder": CustomAutoEncoder,
    "resnetautoencoder": ResNetAutoEncoder,
    # Add more types as needed
}


def get_encoder_from_type(
    mlflow_resource,
    model_class: str,
    model_name: Optional[str] = None,
    model_id: Optional[str] = "",
    version: Optional[int] = 0,
    **kwargs,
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

    cls = ENCODER_CLASSES.get(model_class.lower())
    if cls is None:
        raise ValueError(f"Unknown model class: {model_class}")

    if version > 0:
        return cls.get_model(
            mlflow_resource=mlflow_resource,
            registered_name=model_name,
            version=version,
        )
    elif model_id:
        return cls.get_model(
            mlflow_resource=mlflow_resource,
            run_id=model_id,
        )
    else:
        return cls(
            name=model_name,
            **kwargs,
        )
