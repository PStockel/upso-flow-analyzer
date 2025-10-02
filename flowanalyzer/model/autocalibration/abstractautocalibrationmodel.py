"""Base module for autocalibration model classes."""

import logging
from abc import abstractmethod
from typing import Any, Optional

import mlflow
import torch

from flowanalyzer.autocalibration.ops.normalization import NormalizationParameters
from flowanalyzer.autocalibration.ops.preprocessing import PreprocessingParameters
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import (
    convert_str_to_type,
    get_model_run,
    get_run_artifact_storage,
)


class AbstractAutoCalibrationModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract base class for auto-calibration models. An auto-calibration model is used for
    generating a calibrated output from input and reference data."""

    aggregation: dict | None
    embeddings_config: dict | None
    normalization: NormalizationParameters | None
    preprocessing: PreprocessingParameters | None

    def __init__(
        self,
        name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        **kwargs,
    ):
        """
        Initializes the base model attributes.
        The model for inference is initialized in _initialize_model.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (str): Version of the model defaults to 0 for a newly intialised model
            **kwargs: Additional keyword arguments for model initialization:
                Supported kwargs:
                    - normalization (NormalizationParameters): Normalization parameters.
                    - preprocessing (PreprocessingParameters): Preprocessing parameters.
                    - aggregation (dict): Aggregation configuration.
        """
        self.normalization = kwargs.get("normalization", None)
        self.preprocessing = kwargs.get("preprocessing", None)
        self.aggregation = kwargs.get("aggregation", None)
        self.embeddings_config = kwargs.get("embeddings_config", None)
        super().__init__(name=name, run_id=run_id, version=version, **kwargs)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initializes the model consisting of PytorchModules.
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    @abstractmethod
    def fit(
        self,
        phase: str,
        embeddings: list[Embedding],
        flowdata_reference: list[FlowData],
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

    def log_normalization(self, normalization: NormalizationParameters):
        """Logs the normalization parameters to MLflow.

        Args:
            normalization: Normalization parameters to log

        """
        data_storage = get_run_artifact_storage(self.run_id)
        normalization.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_normalization(cls, run_id: str, model_name: str):
        """Retrieves the logged normalization parameters from MLflow.

        Args:
            run_id: Unique identifier of the MLFlow run the model was trained in.
            model_name: Name of the MLflow model.
        """
        data_storage = get_run_artifact_storage(run_id)
        return NormalizationParameters.load(data_storage, subdir=model_name)

    def log_preprocessing(self, preprocessing: PreprocessingParameters):
        """Logs the preprocessing parameters to MLflow.

        Args:
            preprocessing: Preprocessing parameters to log.
        """
        data_storage = get_run_artifact_storage(self.run_id)
        preprocessing.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_preprocessing(cls, run_id: str, model_name: str):
        """Retrieves the logged preprocessing parameters from MLflow.

        Args:
            run_id: ID of the MLflow run.
            model_name: Name of the MLflow model.
        """
        data_storage = get_run_artifact_storage(run_id)
        return PreprocessingParameters.load(data_storage, subdir=model_name)

    def log_model_specifics(self):
        """Logs model-specific parameters to MLflow at the end of the training run."""
        if hasattr(self, "normalization") and self.normalization is not None:
            self.log_normalization(self.normalization)
        if hasattr(self, "preprocessing") and self.preprocessing is not None:
            self.log_preprocessing(self.preprocessing)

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

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        run = get_model_run(run_id=run_id, model_name=model_name, version=version, alias=alias)
        aggregation = {}
        embeddings_config = {}
        params = {}
        for key, value in run.data.params.items():
            if key.startswith("aggregation_"):
                aggregation[key.replace("aggregation_", "")] = convert_str_to_type(value)
            elif key.startswith("embeddings_config_"):
                embeddings_config[key.replace("embeddings_config_", "")] = convert_str_to_type(
                    value
                )
            else:
                params[key] = value
        params["aggregation"] = aggregation
        params["embeddings_config"] = embeddings_config

        params["run_id"] = run.info.run_id
        if version > 0:
            params["version"] = version

        try:
            params["normalization"] = cls.get_logged_normalization(
                run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No normalization parameters were logged for this model")

        try:
            params["preprocessing"] = cls.get_logged_preprocessing(
                run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No preprocessing parameters were logged for this model")

        return params

    def log_model(
        self,
        input_tensor: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
        input_tensor (Optional[torch.tensor]): Optional Input tensor to log to provide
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
                f"runs:/{params['run_id']}/{artifact_path}"
            )

        return instance
