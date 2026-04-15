"""GaussianProcess model implementation for auto-calibration with MLflow integration."""

import logging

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
        combined_model: Bool indicating whether to use a single model for all phases
        phase_idx_mapping: Dictionary mapping phase names to their respective indices in the
        funcion_smoothness: Float representing the smoothness of the function to be estimated,
            corresponding to the nu parameter of the Matern kernel.
        preprocessing_applied: Bool indicating whether preprocessing has been applied to the data
    """

    model: dict[str, None | GaussianProcessRegressor]
    groundtruth_noise: float
    function_smoothness: float
    combined_model: bool
    phase_idx_mapping: dict[str, int]
    preprocessing_applied: bool

    def _initialize_model(self, **kwargs):
        """ "
        Initialize the GaussianProcess model with hyperparameters for each phase.

        Args:
            **kwargs: Hyperparameters for the GaussianProcess model.
                Supported kwargs:
                - groundtruth_noise (float): percentage of noise to in the ground truth (0 to 1).
                - function_smoothness (float): The smoothness of the function to be estimated.
                    Corresponds to the nu parameter of the Matern kernel.
                    Common values are 0.5 (exponential kernel), 1.5, 2.5,
                    or np.inf (RBF kernel -> smooth).
                - combined_model (bool): Whether to use one model for all phases or separate models
                    for each phase.
                - phase_idx_mapping (dict[str, int]): Mapping of phase names to indices.
                - preprocessing_applied (bool): Whether preprocessing has been applied to the data.

        """
        self.phase_idx_mapping = kwargs.get("phase_idx_mapping", {})
        self.preprocessing_applied = kwargs.get("preprocessing_applied", False)
        self.groundtruth_noise = float(kwargs.get("groundtruth_noise", 0.1))
        self.function_smoothness = float(kwargs.get("function_smoothness", 1.5))

        combined_model_str = kwargs.get("combined_model", "false")
        self.combined_model = (
            combined_model_str.lower() == "true" if isinstance(combined_model_str, str) else False
        )
        self.flow_phases = self.flow_phases if not self.combined_model else ["all_phases"]

        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=1.5, nu=self.function_smoothness
        ) + WhiteKernel(
            noise_level=self.groundtruth_noise,
            noise_level_bounds=(self.groundtruth_noise * 0.1, self.groundtruth_noise * 10),
        )

        self.model = {
            flow_phase: GaussianProcessRegressor(
                kernel=kernel, n_restarts_optimizer=10, optimizer="fmin_l_bfgs_b", normalize_y=True
            )
            for flow_phase in self.flow_phases
        }

    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the GaussianProcess model for the considered phase based on the provided embeddings.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
            tags (dict[str, str]): Tags to associate with the training run.
        """

        if self.combined_model:
            self.fit_combined(
                embeddings=embeddings,
                flowdata_reference=flowdata_reference,
                logger=logger,
            )
        else:
            self.fit_separate(
                embeddings=embeddings,
                flowdata_reference=flowdata_reference,
                logger=logger,
            )
        self.log_model(artifact_path=self.name)
        self.log_model_metrics()

    def fit_separate(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the GaussianProcess model for each phase separately based on the provided embeddings.
        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of embeddings accessible by
                phase as key.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of reference flow data
                accessible by phase as key.
            logger (logging.Logger | None): Logger for logging messages
        """

        self.validate_keys(
            embedding_keys=embeddings.keys(), flowdata_keys=flowdata_reference.keys()
        )

        for phase in self.model.keys():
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

    def fit_combined(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the GaussianProcess model for all phases using a combined model.

        Args:
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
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

        self.preprocessing_applied = embeddings[next(iter(embeddings))][0].preprocessed

        if self.preprocessing_applied:
            x = np.concatenate(embedding_array_per_phase, axis=1)
        else:
            x = embedding_array_per_phase[0]

        y = np.array(
            [[flowdata.flowrate for flowdata in flowdata_reference[phase]] for phase in phases]
        ).T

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

        self.model["all_phases"].fit(x, y)
        y_pred = self.model["all_phases"].predict(x)
        mlflow.log_metric("r2_score", r2_score(y, y_pred))

    def log_model_metrics(self):
        """
        Log model hyperparameters and metrics to MLflow.
        """
        for phase in self.model.keys():
            kernel = self.model[phase].kernel_
            mlflow.log_param(f"kernel_{phase}", kernel)
            # alpha = self.model[phase].alpha_
            # mlflow.log_param(f"alpha_{phase}", alpha)
            n_features_in = self.model[phase].n_features_in_
            mlflow.log_param(f"n_features_in_{phase}", n_features_in)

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

        if self.combined_model:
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

        else:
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

    def validate_keys(self, embedding_keys: list[str], flowdata_keys: list[str]) -> None:
        """
        Validate that the keys in embeddings and flowdata_reference match the model keys.
        Args:
            embedding_keys (list[str]): List of keys in the embeddings dictionary.
            flowdata_keys (list[str]): List of keys in the flowdata_reference dictionary.
        Raises:
            ValueError: If the keys do not match.
        """
        model_keys = set(self.model.keys())
        embedding_keys = set(embedding_keys)
        flowdata_keys = set(flowdata_keys)

        if model_keys != embedding_keys:
            raise ValueError(
                f"Model phases {model_keys} do not match embedding phases {embedding_keys}. "
                f"Missing in embeddings: {model_keys - embedding_keys}, "
                f"Extra in embeddings: {embedding_keys - model_keys}"
            )

        if model_keys != flowdata_keys:
            raise ValueError(
                f"Model phases {model_keys} do not match flowdata_reference phases {flowdata_keys}."
                f"Missing in flowdata_reference: {model_keys - flowdata_keys}, "
                f"Extra in flowdata_reference: {flowdata_keys - model_keys}"
            )
