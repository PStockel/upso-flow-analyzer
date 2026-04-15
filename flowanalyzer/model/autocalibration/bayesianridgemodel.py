"""BayesianRidge model implementation for auto-calibration with MLflow integration."""

import logging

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
        """
        Initalize the BayesianRidge model with hyperparameters for each phase.

        Args:
            **kwargs: Hyperparameters for the BayesianRidge model.
                Supported kwargs:
                - bayes_alpha_1 (float): First BayesianRidge hyperparameter.Defaults to 1e-3
                - bayes_alpha_2 (float): Second BayesianRidge hyperparameter. Defaults to 1e-2

        """
        self.bayes_alpha_1 = float(kwargs.get("bayes_alpha_1", 1e-3))
        self.bayes_alpha_2 = float(kwargs.get("bayes_alpha_2", 1e-2))

        self.model = {
            flow_phase: BayesianRidge(alpha_1=self.bayes_alpha_1, alpha_2=self.bayes_alpha_2)
            for flow_phase in self.flow_phases
        }

    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the BayesianRidge model for the considered phase based on the provided embeddings.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
            logger (logging.Logger | None): Logger for logging messages
            one_model_for_all (bool): Whether to use one model for all phases or separate models
                for each phase.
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

            x = np.squeeze(
                np.array([embedding.get_combined_embedding() for embedding in phase_embeddings])
            )
            y = np.squeeze(np.array([flowdata.flowrate for flowdata in phase_flowdata]))

            self.model[phase].fit(x, y)

            y_pred = self.model[phase].predict(x)
            mlflow.log_metric(f"r2_score_{phase}", r2_score(y, y_pred))

        self.log_model(artifact_path=self.name)
        self.log_model_metrics()

    def predict_flowrates(
        self, embeddings: dict[str, list[Embedding]]
    ) -> dict[str, list[FlowData]]:
        """
        Predict the flow rate for a given phase and embedding using the autocalibration model.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.

        Returns:
            dict[str, list[FlowData]]: Dictionary of Flowdata ordered by phase with
                predicted flowrates.
        """
        flowdata = {}
        for phase, phase_embeddings in embeddings.items():
            flowrate_predictions = self.model[phase].predict(
                np.squeeze(
                    np.array(
                        [
                            embedding.get_combined_embedding().reshape(-1)
                            for embedding in phase_embeddings
                        ]
                    )
                )
            )
            flowdata[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=embedding.timestamp,
                    flowrate=flowrate_predictions[idx],
                    source_file=embedding.source_file,
                )
                for idx, embedding in enumerate(phase_embeddings)
            ]

        return flowdata

    def log_model_metrics(self):
        """Log model hyperparameters and metrics to MLflow."""
        for phase in self.model.keys():
            alpha_ = self.model[phase].alpha_
            lambda_ = self.model[phase].lambda_
            mlflow.log_param(f"bayes_alpha_{phase}", alpha_)
            mlflow.log_param(f"bayes_lambda_{phase}", lambda_)
            # sigma_ = self.model[phase].sigma_
            # mlflow.log_param(f"bayes_sigma_{phase}", sigma_ if sigma_ is not None else "None")
