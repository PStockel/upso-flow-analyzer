"""Base module for autocalibration model classes."""

import logging
from abc import abstractmethod
from typing import Any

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

    embedding_model_config: dict | None
    model: dict
    flow_phases: list[str]

    def __init__(
        self,
        name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        flow_phases: list[str] | None = None,
        embedding_model_config: dict = {"model_name": "unknown", "run_id": "unknown"},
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
                    - embedding_model_config (dict): Configuration of the embeddings model used
                        for generating the embeddings.
        """

        self.flow_phases = flow_phases
        super().__init__(name=name, run_id=run_id, version=version, **kwargs)
        self.embedding_model_config = embedding_model_config

    @abstractmethod
    def fit(
        self,
        embeddings: dict[str, list[Embedding]],
        flowdata_reference: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
        **kwargs,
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

        raise NotImplementedError("predict_flowrate method must be implemented in subclasses.")

    @classmethod
    def get_model_params(  # noqa C901
        cls,
        model_name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        alias: str = "",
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

            if key.startswith("phase_idx_mapping"):
                if "phase_idx_mapping" not in params:
                    params["phase_idx_mapping"] = {}
                params["phase_idx_mapping"][key.split("_")[-1]] = int(value)

            if key == "flow_phases":
                params[key] = value.strip("[]").replace("'", "").replace(" ", "").split(",")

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
        input_tensor: torch.Tensor | None = None,
        artifact_path: str | None = None,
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
        run_id: str | None = None,
        registered_model_name: str | None = None,
        version: int = 0,
        alias: str = "",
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
