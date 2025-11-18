"""BayesianRidge model implementation for auto-calibration with MLflow integration."""

import logging
from typing import Optional

import mlflow
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.versioning import log_sensor_data


class GaussianProcessModel(AbstractAutoCalibrationModel):
    """GaussianProcess model for auto-calibration with multiple phases.

    This model supports different phase configurations ('water', 'oil', 'gas' or
    'liquid', 'gas') and provides MLflow integration for model versioning and tracking.

    Attributes:
        model: Dictionary of GaussianProcess models keyed by phase name
        groundtruth_noise: Float representing the noise level in the ground truth data
    """

    model: dict[str, None | GaussianProcessRegressor]
    groundtruth_noise: float

    def _initialize_model(self, **kwargs):
        """ "
        Initalize the GaussianProcess model with hyperparameters for each phase.

        Args:
            **kwargs: Hyperparameters for the GaussianProcess model.
                Supported kwargs:
                - groundtruth_noise (float): percentage of noise to in the ground truth (0 to 1).
                - combine_to_liquid (bool): Whether to combine the phases into a single
                liquid phase. Defaults to False

        """

        self.groundtruth_noise = float(kwargs.get("groundtruth_noise", 0.1))

        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=1.0, nu=2.5)  # well suited for less smooth functions
            + WhiteKernel(noise_level=self.groundtruth_noise, noise_level_bounds=(1e-5, 1e1))
        )

        if self.aggregation["combine_to_liquid"]:
            self.model = {
                "liquid": GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=10,
                    optimizer="fmin_l_bfgs_b",
                    normalize_y=True,
                ),
                "gas": GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=10,
                    optimizer="fmin_l_bfgs_b",
                    normalize_y=True,
                ),
            }
        else:
            self.model = {
                "water": GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=10,
                    optimizer="fmin_l_bfgs_b",
                    normalize_y=True,
                ),
                "oil": GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=10,
                    optimizer="fmin_l_bfgs_b",
                    normalize_y=True,
                ),
                "gas": GaussianProcessRegressor(
                    kernel=kernel,
                    n_restarts_optimizer=10,
                    optimizer="fmin_l_bfgs_b",
                    normalize_y=True,
                ),
            }

    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the GaussianProcess model for the considered phase based on the provided embeddings.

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
