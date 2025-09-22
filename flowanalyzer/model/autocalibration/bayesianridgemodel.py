"""BayesianRidge model implementation for auto-calibration with MLflow integration."""

from typing import Optional

import mlflow
import numpy as np
import torch
from sklearn.linear_model import BayesianRidge
from sklearn.metrics import r2_score

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.autocalibration.abstractautocalibrationmodel import (
    AbstractAutoCalibrationModel,
)
from flowanalyzer.utils.mlflowutils import str_to_bool


class BayesianRidgeModel(AbstractAutoCalibrationModel):
    """BayesianRidge model for auto-calibration with multiple phases.

    This model supports different phase configurations ('water', 'oil', 'gas' or
    'liquid', 'gas') and provides MLflow integration for model versioning and tracking.

    Attributes:
        model: Dictionary of BayesianRidge models keyed by phase name
        bayes_alpha_1: First BayesianRidge hyperparameter
        bayes_alpha_2: Second BayesianRidge hyperparameter
        combine_to_liquid: Whether to combine phases into liquid and gas
    """

    model: dict[str, None | BayesianRidge]
    bayes_alpha_1: float
    bayes_alpha_2: float
    combine_to_liquid: bool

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
        self.combine_to_liquid = str_to_bool(kwargs.get("combine_to_liquid", False))

        if self.combine_to_liquid:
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
        mlflow_resource: mlflow,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        tags: dict[str, str],
    ):
        """
        Fit the BayesianRidge model for the considered phase based on the provided embeddings.

        Args:
            mlflow_resource (mlflow): Mlflow client for model versioning
            phase (str): The phase for which to fit the normalization parameters. Parameters
                can be 'water', 'oil', and 'gas' (combine_to_liquid==false) or 'liquid' and
                'gas' (combine_to_liquid==true)
            embeddings (dict[str, list[Embedding]]): Dictionary of Embeddings ordered by phase.
            flowdata_reference (dict[str, list[FlowData]]): Dictionary of Flowdata ordered by
                phase model fitting.
            logger: A logger object to use for logging messages.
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

        with self.log_training(
            mlflow_resource=mlflow_resource,
            params=self.to_params_dict(exclude=["normalization", "preprocessing"]),
            tags=tags,
        ):
            for phase in self.model.keys():
                # Get embeddings and flowdata for this phase
                phase_embeddings = embeddings[phase]
                phase_flowdata = flowdata_reference[phase]

                self.log_input(
                    mlflow_resource=mlflow_resource,
                    input_list=phase_embeddings,
                    name=f"embeddings_{phase}",
                )

                x = np.squeeze(
                    np.array([embedding.embedding_data for embedding in phase_embeddings])
                )
                y = np.squeeze(np.array([flowdata.flowrate for flowdata in phase_flowdata]))

                self.model[phase].fit(x, y)

                y_pred = self.model[phase].predict(x)
                mlflow_resource.log_metric(f"r2_score_{phase}", r2_score(y, y_pred))

            self.log_model(mlflow_resource=mlflow_resource, artifact_path=self.name)

    def predict_flowrate(self, phase: str, embedding: Embedding) -> float:
        """
        Predict the flow rate for a given phase and embedding using the autocalibration model.

        Args:
            phase (str): The phase for which to predict the flow rate.
            embedding (Embedding): The embedding object containing the data to use for prediction.
            model (AutoCalibrationModel): The autocalibration model to use for prediction.

        Returns:
            float: The predicted flow rate.
        """

        if phase not in self.model:
            raise ValueError(f"No model found for phase '{phase}'")
        flowrate_prediction = self.model[phase].predict(embedding.embedding_data.reshape(1, -1))[0]

        return flowrate_prediction

    def log_model(
        self,
        mlflow_resource: mlflow,
        input_tensor: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
        mlflow_resource (mlflow): MLflow client instance.
        input_tensor (Optional[torch.tensor]): Optional Input tensor to log to provide
            model signature in mlflow.
        artifact_path (Optional[str]): Optional path to the model file within
            the MLflow artifact store.

        """
        # TODO: Improve the input handling -> has to support any input type
        signature = None
        if input_tensor is not None:
            signature = mlflow_resource.models.infer_signature(
                model_input=input_tensor.detach().cpu().numpy().astype("float64"),
                model_output=self.forward(input_tensor).detach().cpu().numpy().astype("float64"),
            )

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=signature)

        # logg the submodules
        for phase, bayes_model in self.model.items():
            mlflow_resource.sklearn.log_model(bayes_model, f"{artifact_path}/BayesianRidge/{phase}")

    @classmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id the trained model was trained in (equals its model_id) or the name the model
        was registered with and the version.

        Args:
            mlflow_resource (mlflow): MLflow client instance.
            run_id (Optional[str]): ID of the MLflow run.
            registered_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.

        """
        params = cls.get_model_params(
            mlflow_resource=mlflow_resource,
            run_id=run_id,
            model_name=registered_name,
            version=version,
        )

        instance = cls(**params)

        return instance
