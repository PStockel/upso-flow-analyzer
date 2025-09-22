"""Model utility functions."""

from typing import Optional

from mlflow.pyfunc import PythonModel

from flowanalyzer.model.autocalibration.bayesianridgemodel import BayesianRidgeModel
from flowanalyzer.model.fingerprint.customautoencoder import CustomAutoEncoder
from flowanalyzer.model.fingerprint.resnetencoder import ResNetAutoEncoder

ENCODER_CLASSES = {
    "customautoencoder": CustomAutoEncoder,
    "resnetautoencoder": ResNetAutoEncoder,
    "bayesianridgemodel": BayesianRidgeModel,
    # Add more types as needed
}


def get_model_from_class(
    mlflow_resource,
    model_class: str,
    model_name: Optional[str] = None,
    model_id: Optional[str] = "",
    version: Optional[int] = 0,
    **kwargs,
) -> PythonModel:
    """
    Factory function to get an encoder based on the model type.

    Args:
        mlflow_resource: mlflow resource
        model_class: Type of the model (e.g., 'customautoencoder', 'resnetautoencoder').
        model_name: Name of the model.
        model_id: Unique identifier for the model.
        version: Version of the model. Defaults to 0 for a newly initialized model.
        **kwargs: Additional parameters specific to the model type.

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
