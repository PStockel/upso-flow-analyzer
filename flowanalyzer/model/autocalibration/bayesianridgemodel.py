"""BayesianRidge model implementation for auto-calibration with MLflow integration."""

import logging
from typing import Optional

import mlflow
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import r2_score

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.versioning import log_sensor_data


class BayesianRidgeModel(AbstractAutoCalibrationModel):
    """BayesianRidge model for auto-calibration with multiple phases.

    This model supports different phase configurations ('water', 'oil', 'gas' or
    'liquid', 'gas') and provides MLflow integration for model versioning and tracking.

    Attributes:
        model: Dictionary of BayesianRidge models keyed by phase name
        bayes_alpha_1: First BayesianRidge hyperparameter
        bayes_alpha_2: Second BayesianRidge hyperparameter
    """

    model: dict[str, None | BayesianRidge]
    bayes_alpha_1: float
    bayes_alpha_2: float

    def _initialize_model(self, **kwargs):
        """ "
        Initalize the BayesianRidge model with hyperparameters for each phase.

        Args:
            **kwargs: Hyperparameters for the BayesianRidge model.
                Supported kwargs:
                - bayes_alpha_1 (float): First BayesianRidge hyperparameter.Defaults to 1e-3
                - bayes_alpha_2 (float): Second BayesianRidge hyperparameter. Defaults to 1e-2
                - combine_to_liquid (bool): Whether to combine the phases into a single
                liquid phase. Defaults to False

        """
        self.bayes_alpha_1 = float(kwargs.get("bayes_alpha_1", 1e-3))
        self.bayes_alpha_2 = float(kwargs.get("bayes_alpha_2", 1e-2))

        if self.aggregation["combine_to_liquid"]:
            self.model = {
                "liquid": BayesianRidge(alpha_1=self.bayes_alpha_1, alpha_2=self.bayes_alpha_2),
                "gas": BayesianRidge(alpha_1=self.bayes_alpha_1, alpha_2=self.bayes_alpha_2),
            }
        else:
            self.model = {
                "water": BayesianRidge(alpha_1=self.bayes_alpha_1, alpha_2=self.bayes_alpha_2),
                "oil": BayesianRidge(alpha_1=self.bayes_alpha_1, alpha_2=self.bayes_alpha_2),
                "gas": BayesianRidge(alpha_1=self.bayes_alpha_1, alpha_2=self.bayes_alpha_2),
            }

    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the BayesianRidge model for the considered phase based on the provided embeddings.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
            tags (dict[str, str]): Tags to associate with the training run.
        """
        # TODO: Currently a model for each phase would be logged. Change training, so that
        # all phases are fitted before logging the model

        # Validate that all keys match across model, embeddings, and flowdata_reference
        model_keys = set(self.model.keys())
        embedding_keys = set(embeddings.keys())
        flowdata_keys = set(flowdata_reference.keys())

        if model_keys != embedding_keys:
            raise ValueError(
                f"Model phases {model_keys} do not match embedding phases {embedding_keys}. "
                f"Missing in embeddings: {model_keys - embedding_keys}, "
                f"Extra in embeddings: {embedding_keys - model_keys}"
            )

        if model_keys != flowdata_keys:
            raise ValueError(
                f"Model phases {model_keys} do not match flowdata_reference phases "
                f"{flowdata_keys}. Missing in flowdata_reference: "
                f"{model_keys - flowdata_keys}, "
                f"Extra in flowdata_reference: {flowdata_keys - model_keys}"
            )

        for phase in self.model.keys():
            # Get embeddings and flowdata for this phase
            phase_embeddings = embeddings[phase]
            phase_flowdata = flowdata_reference[phase]

            log_sensor_data(
                input_list=phase_embeddings,
                name=f"embeddings_{phase}",
            )

            x = np.squeeze(np.array([embedding.embedding_data for embedding in phase_embeddings]))
            y = np.squeeze(np.array([flowdata.flowrate for flowdata in phase_flowdata]))

            self.model[phase].fit(x, y)

            y_pred = self.model[phase].predict(x)
            mlflow.log_metric(f"r2_score_{phase}", r2_score(y, y_pred))

        self.log_model(artifact_path=self.name)

    def predict_flowrate(self, phase: str, embedding: Embedding) -> float:
        """
        Predict the flow rate for a given phase and embedding using the autocalibration model.

        Args:
            phase (str): The phase for which to predict the flow rate.
            embedding (Embedding): The embedding object containing the data to use for prediction.

        Returns:
            float: The predicted flow rate.
        """

        if phase not in self.model:
            raise ValueError(f"No model found for phase '{phase}'")
        flowrate_prediction = self.model[phase].predict(embedding.embedding_data.reshape(1, -1))[0]

        return flowrate_prediction
