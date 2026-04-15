"""RandomForest model implementation for auto-calibration with MLflow integration."""

import logging

import mlflow
import numpy as np
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.versioning import log_sensor_data


class RandomForestModel(AbstractAutoCalibrationModel):
    """RandomForest model for auto-calibration with multiple phases.

    This model supports different phase configurations ('water', 'oil', 'gas' or
    'liquid', 'gas') and provides MLflow integration for model versioning and tracking.

    Attributes:
        model: Dictionary of RandomForest models keyed by phase name
        filter_window_len: Length of the Savitzky-Golay filter window applied to the groundtruth
            flowrate data
        depth: Maximum depth of the RandomForest trees
    """

    model: dict[str, None | RandomForestRegressor]
    filter_window_len: int
    depth: int

    def _initialize_model(self, **kwargs):
        """
        Initialize the RandomForest model with hyperparameters for each phase.

        Args:
            **kwargs: Hyperparameters for the RandomForest model.
                Supported kwargs:
                - groundtruth_noise (float): percentage of noise to in the ground truth (0 to 1).
                - combine_to_liquid (bool): Whether to combine the phases into a single
                liquid phase. Defaults to False

        """
        self.depth = int(kwargs.get("depth", 2))
        self.filter_window_len = int(kwargs.get("filter_window_len", 300))

        self.model = {
            flow_phase: RandomForestRegressor(max_depth=self.depth, random_state=0)
            for flow_phase in self.flow_phases
        }

    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the RandomForest model for the considered phase based on the provided embeddings.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
            tags (dict[str, str]): Tags to associate with the training run.
        """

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
                np.array(
                    [
                        embedding.get_combined_embedding().reshape(-1)
                        for embedding in phase_embeddings
                    ]
                )
            )
            y = np.squeeze(np.array([flowdata.flowrate for flowdata in phase_flowdata]))

            y = savgol_filter(y, window_length=self.filter_window_len, polyorder=5)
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
        flowrate_prediction = self.model[phase].predict(
            embedding.get_combined_embedding().reshape(1, -1)
        )[0]

        return flowrate_prediction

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
