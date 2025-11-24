"""Base module for autocalibration model classes."""

import logging
from abc import abstractmethod
from typing import Any, Optional

import mlflow
import torch

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import (
    get_model_run,
)


class AbstractAutoCalibrationModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract base class for auto-calibration models. An auto-calibration model is used for
    generating a calibrated output from input and reference data."""

    flow_phases: list[str]
    embedding_model_config: dict | None

    def __init__(
        self,
        name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        combine_to_liquid: bool = False,
        embedding_model_config: Optional[dict] = {"model_name": "unknown", "run_id": "unknown"},
        **kwargs,
    ):
        """
        Initializes the base model attributes.
        The model for inference is initialized in _initialize_model.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (str): Version of the model defaults to 0 for a newly initialized model
            **kwargs: Additional keyword arguments for model initialization:
                Supported kwargs:
                    - flow_phases (list[str]): List of flow phases considered in the model.
                    - embedding_model_config (dict): Configuration of the embeddings model used
                        for generating the embeddings.
        """
        if combine_to_liquid:
            flow_phases = ["gas", "liquid"]
        else:
            flow_phases = ["gas", "water", "oil"]
        self.flow_phases = flow_phases
        super().__init__(name=name, run_id=run_id, version=version, **kwargs)
        self.embedding_model_config = embedding_model_config

    @abstractmethod
    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the AutoCalibration model for the considered phase based on the provided embeddings.

        Args:
            phase (str): The phase for which to fit the normalization parameters. Parameters can be
                'water', 'oil', and 'gas' (combine_to_liquid==false) or 'liquid' and 'gas'
                (combine_to_liquid==false)
            embeddings: List of Embedding objects containing the embedding data used for fitting.
            flowdata_reference: FlowData object containing the reference flow rates used for
                model fitting.
            logger: A logger object to use for logging messages.
        """

        raise NotImplementedError("fit method must be implemented in subclasses.")

    @abstractmethod
    def predict_flowrate(self, phase: str, embedding: Embedding) -> float:
        """
        Predict the flow rate for a given phase and embedding using the autocalibration model.

        Args:
            phase (str): The phase for which to predict the flow rate.
            embedding (Embedding): The embedding object containing the data to use for prediction.

        Returns:
            float: The predicted flow rate.
        """

        raise NotImplementedError("predict_flowrate method must be implemented in subclasses.")

    @classmethod
    def get_model_params(
        cls,
        model_name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        alias: Optional[str] = "",
    ) -> dict[str, Any]:
        """Retrieves the parameters logged during the MLflow run.

        Args:
            model_name (str): Name of the model.
            run_id (str): ID of the MLflow run.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the model.

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)
        embedding_model_config = {
            "embedding_model_name": "unknown",
            "embedding_model_run_id": "unknown",
        }
        params = {}
        for key, value in run.data.params.items():
            if key == "embedding_model_config":
                embedding_model_config["embedding_model_name"] = value["model_name"]
                embedding_model_config["embedding_model_run_id"] = value["run_id"]
            elif "embedding_model_config" in key:
                if "model_name" in key:
                    embedding_model_config["embedding_model_name"] = value
                elif "run_id" in key:
                    embedding_model_config["embedding_model_run_id"] = value
            else:
                params[key] = value

        if (
            embedding_model_config
            == {"embedding_model_name": "unknown", "embedding_model_run_id": "unknown"}
            and "embedding_model_config" in run.data.tags
        ):
            embedding_model_config = run.data.tags["embedding_model_config"]
        params["embedding_model_config"] = embedding_model_config

        model_name = run.data.tags["model_name"]
        params["registered_name"] = model_name if model_name is not None else ""

        params["run_id"] = run.info.run_id
        if version > 0:
            params["version"] = version
        return params

    def log_model(  # TODO: move to non-model function?
        self,
        input_tensor: Optional[torch.Tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
        input_tensor (Optional[torch.Tensor]): Optional Input tensor to log to provide
            model signature in mlflow.
        artifact_path (Optional[str]): Optional path to the model file within
            the MLflow artifact store.

        """
        # TODO: Improve the input handling -> has to support any input type
        signature = None
        if input_tensor is not None:
            signature = mlflow.models.infer_signature(
                model_input=input_tensor.detach().cpu().numpy().astype("float64"),
                model_output=self.forward(input_tensor).detach().cpu().numpy().astype("float64"),
            )

        mlflow.pyfunc.log_model(artifact_path=artifact_path, python_model=self, signature=signature)

        # log the submodules
        for phase, sub_model in self.model.items():
            mlflow.sklearn.log_model(sub_model, f"{artifact_path}/submodules/{phase}")

    # TODO: generalize to BaseModel?
    @classmethod
    def get_model(
        cls,
        run_id: Optional[str] = None,
        registered_model_name: Optional[str] = None,
        version: Optional[int] = 0,
        alias: Optional[str] = "",
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id the trained model was trained in (equals its run_id) or the name the model
        was registered with and the version.

        Args:
            run_id (Optional[str]): Unique identifier of the MLFlow run the model was trained in.
            registered_model_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.
            alias (Optional[str]): Alias of the model.

        """
        params = cls.get_model_params(
            run_id=run_id,
            model_name=registered_model_name,
            version=version,
            alias=alias,
        )

        instance = cls(**params)

        # load the submodules
        for phase in instance.model.keys():
            artifact_path = f"{instance.name}/submodules/{phase}"
            instance.model[phase] = mlflow.sklearn.load_model(
                f"runs:/{params['run_id']}/{artifact_path}",
            )

        return instance
