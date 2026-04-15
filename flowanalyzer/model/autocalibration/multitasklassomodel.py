"""MultiTaskLasso model implementation for auto-calibration with MLflow integration."""

import logging

import mlflow
import numpy as np
from sklearn.linear_model import MultiTaskLasso
from sklearn.metrics import r2_score

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.model.versioning import log_sensor_data


class MultiTaskLassoModel(AbstractAutoCalibrationModel):
    """MultiTaskLasso model for auto-calibration with multiple phases predicted using one model.

    Attributes:
        model: Dictionary of MultiTaskLasso models keyed by phase name
        phase_idx_mapping: Dictionary mapping phase names to their respective indices in the
            output of the MultiTaskLasso model
    """

    model: dict[str, MultiTaskLasso]
    phase_idx_mapping: dict[str, int]
    preprocessing_applied: bool

    def _initialize_model(self, **kwargs):
        """Initialize the underlying MultiTaskLasso estimator for all phases.

        This method configures a single :class:`MultiTaskLasso` instance that jointly
        predicts the flowrates for all phases using the provided hyperparameters.

        Args:
            **kwargs: Configuration options for the MultiTaskLasso model.
                Supported keys are:
                    - alpha (float, optional): L1 regularization strength passed to
                      :class:`MultiTaskLasso`. Defaults to ``0.1`` if not provided.
                    - phase_idx_mapping (dict[str, int], optional): Mapping from phase
                      name to its column index in the multi-output target array.
                    - preprocessing_applied (bool | str, optional): Flag indicating
                      whether preprocessing has already been applied to the embeddings.
                      String values such as ``"true"``/``"false"`` (case-insensitive)
                      are converted to the corresponding boolean value.
        """
        self.phase_idx_mapping = kwargs.get("phase_idx_mapping", {})

        preprocessing_applied = kwargs.get("preprocessing_applied", False)
        if isinstance(preprocessing_applied, str):
            preprocessing_applied = preprocessing_applied.lower() == "true"
        self.preprocessing_applied = preprocessing_applied
        alpha = float(kwargs.get("alpha", 0.1))
        self.model = {}
        self.model["all_phases"] = MultiTaskLasso(alpha=alpha, random_state=42)

    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        """
        Fit the MultiTaskLasso model for the considered phase based on the provided embeddings.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
            logger (logging.Logger | None): Logger for logging messages
            one_model_for_all (bool): Whether to use one model for all phases or separate models
                for each phase.
            preprocessing_applied (bool): Whether preprocessing has been applied to the data.
        """

        phases = list(embeddings.keys())
        self.phase_idx_mapping = {phase: idx for idx, phase in enumerate(phases)}

        # check if embeddings per phase are equal
        embedding_array_per_phase = [
            np.array(
                [embedding.get_combined_embedding().reshape(-1) for embedding in embeddings[phase]]
            )
            for phase in phases
        ]
        self.preprocessing_applied = False
        eps = 1e-6
        for phase_array in embedding_array_per_phase[1:]:
            if np.any(abs(phase_array - embedding_array_per_phase[0]) > eps):
                self.preprocessing_applied = True
                break

        if self.preprocessing_applied:
            x = np.concatenate(embedding_array_per_phase, axis=1)
        else:
            x = embedding_array_per_phase[0]

        log_sensor_data(
            input_list=[
                Embedding(
                    timestamp=embedding.timestamp,
                    embedding_data=x[idx],
                    source_file=embedding.source_file,
                )
                for idx, embedding in enumerate(embeddings[phases[0]])
            ],
            name="embeddings_all_phases",
        )

        y = np.array(
            [[flowdata.flowrate for flowdata in flowdata_reference[phase]] for phase in phases]
        ).T

        self.model["all_phases"].fit(x, y)
        y_pred = self.model["all_phases"].predict(x)
        mlflow.log_metric("r2_score", r2_score(y, y_pred))

        self.log_model(artifact_path=self.name)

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

        phases = list(embeddings.keys())
        if self.preprocessing_applied:
            x = np.concatenate(
                [
                    np.array(
                        [
                            embedding.get_combined_embedding().reshape(-1)
                            for embedding in embeddings[phase]
                        ]
                    )
                    for phase in phases
                ],
                axis=1,
            )
        else:
            x = np.squeeze(
                np.array(
                    [
                        embedding.get_combined_embedding().reshape(-1)
                        for embedding in embeddings[phases[0]]
                    ]
                )
            )

        flowrate_predictions = self.model["all_phases"].predict(x)
        flowdata = {
            phase: [
                FlowData(
                    phase_name=phase,
                    timestamp=embedding.timestamp,
                    flowrate=flowrate_predictions[idx, phase_idx],
                    source_file=embedding.source_file,
                )
                for idx, embedding in enumerate(embeddings[phase])
            ]
            for phase, phase_idx in self.phase_idx_mapping.items()
        }

        return flowdata
