"""Model utility functions."""

from logging import Logger
from typing import Optional, Union

from flowanalyzer.model.autocalibration.bayesianridgemodel import BayesianRidgeModel
from flowanalyzer.model.autocalibration.guassianprocessmodel import GaussianProcessModel
from flowanalyzer.model.autocalibration.randomforestmodel import RandomForestModel
from flowanalyzer.model.fingerprint.betavariationalautoencoder import BetaVariationalAutoEncoder
from flowanalyzer.model.fingerprint.ematresnetautoencoder import EmatResNetAutoEncoder
from flowanalyzer.model.fingerprint.resnetencoder import ResNetAutoEncoder
from flowanalyzer.model.fingerprint.vitencoder import ViTAutoEncoder

ENCODER_CLASSES = {
    "resnetautoencoder": ResNetAutoEncoder,
    "vitautoencoder": ViTAutoEncoder,
    "bayesianridgemodel": BayesianRidgeModel,
    "gaussianprocessmodel": GaussianProcessModel,
    "randomforestmodel": RandomForestModel,
    "ematresnetautoencoder": EmatResNetAutoEncoder,
    "betavariationalautoencoder": BetaVariationalAutoEncoder,
    # Add more types as needed
}


def get_model_from_class(  # noqa: PLR0913
    model_class: str,
    model_name: Optional[str] = None,
    run_id: Optional[str] = "",
    version: Optional[int] = 0,
    alias: Optional[str] = "",
    logger: Logger | None = None,
    **kwargs,
) -> Union[
    ResNetAutoEncoder,
    ViTAutoEncoder,
    BayesianRidgeModel,
    GaussianProcessModel,
    RandomForestModel,
    EmatResNetAutoEncoder,
    BetaVariationalAutoEncoder,
]:
    """
    Factory function to get an encoder based on the model type.

    Args:
        model_class: Type of the model (e.g., 'customautoencoder', 'resnetautoencoder').
        model_name: Name of the model (ventually the name the model was registered with).
        run_id: Unique identifier of the MLFlow run the model was trained in.
        version: Version of the model. Defaults to 0 for a newly initialized model.
        alias: Alias for the model.
        **kwargs: Additional parameters specific to the model type.

    Returns:
        Encoder instance corresponding to the model type.
    """
    # TODO: find model class based on name
    cls = ENCODER_CLASSES.get(model_class.lower())
    if cls is None:
        raise ValueError(f"Unknown model class: {model_class}")

    if alias or version > 0:  # TODO: make hierarchy explicit
        return cls.get_model(
            registered_model_name=model_name,
            version=version,
            alias=alias,
        )
    elif run_id:
        return cls.get_model(
            run_id=run_id,
        )
    else:
        if logger:
            logger.info(f"Initializing new model of class {model_class} with name {model_name}.")
        return cls(
            name=model_name,
            **kwargs,
        )
