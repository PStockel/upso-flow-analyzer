"""Abstract baseclass for the feature models."""

import logging
from abc import abstractmethod

import mlflow

from flowanalyzer.data.flow.feature import (
    Feature,
)


class AbstractFeatureCalculator(mlflow.pyfunc.PythonModel):
    """
    Abstract base class for feature calculator models. A feature calculator model
    is used to predict features from flow features.
    """

    @abstractmethod
    def fit(self, logger: logging.Logger | None = None, **kwargs: dict):
        """
        Fit the AbstractFeatureCalculator class.

        Args:
            logger: A logger object to use for logging messages.
            kwargs: Fitting parameters.
        """
        raise NotImplementedError("This method must be implemented by subclasses.")

    @abstractmethod
    def predict(self, context, model_input: dict) -> list[Feature]:
        """
        Predict features with the AbstractFeatureCalculator class.

        Args:
            logger: A logger object to use for logging messages.
            kwargs: Prediction parameters.

        Returns:
            List of predicted features
        """
        raise NotImplementedError("This method must be implemented by subclasses.")
