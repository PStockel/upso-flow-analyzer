"""Base module for autocalibration model classes."""

import logging
from abc import abstractmethod
from typing import Any, Optional

import mlflow

from flowanalyzer.autocalibration.ops.normalization import NormalizationParameters
from flowanalyzer.autocalibration.ops.preprocessing import PreprocessingParameters
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import get_model_run, get_run_artifact_storage


class AbstractAutoCalibrationModel(mlflow.pyfunc.PythonModel, VersionedModel):
    """Abstract base class for auto-calibration models. An auto-calibration model is used for
    generating a calibrated output from input and reference data."""

    normalization: NormalizationParameters | None
    preprocessing: PreprocessingParameters | None

    def __init__(
        self,
        name: Optional[str] = None,
        model_id: Optional[str] = None,
        version: Optional[int] = 0,
        **kwargs,
    ):
        """
        Initializes the base model attributes.
        The model for inference is initialized in _initialize_model.

        Args:
            name (str): Name of the model.
            model_id (str): Unique identifier for the model.
            version (str): Version of the model defaults to 0 for a newly intialised model
            **kwargs: Additional keyword arguments for model initialization:
                Supported kwargs:
                    - normalization (NormalizationParameters): Normalization parameters.
                    - preprocessing (PreprocessingParameters): Preprocessing parameters.
        """

        super().__init__(name=name, model_id=model_id, version=version, **kwargs)
        self.normalization = kwargs.get("normalization", None)
        self.preprocessing = kwargs.get("preprocessing", None)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initializes the model consitsing of PytorchModules.
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    @abstractmethod
    def fit(
        self,
        mlflow_resource: mlflow,
        phase: str,
        embeddings: list[Embedding],
        flowdata_reference: list[FlowData],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the AutoCalibration model for the considered phase based on the provided embeddings.

        Args:
            mlflow_resource (mlflow): Mlflow client for model versioning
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

    def log_normalization(self, normalization: NormalizationParameters, mlflow_resource: mlflow):
        """Logs the normalization parameters to MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run: Active MLflow run.
            artifact_path: Path to the artifact directory.

        """
        data_storage = get_run_artifact_storage(mlflow_resource, self.model_id)
        normalization.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_normalization(cls, mlflow_resource: mlflow, run_id: str, model_name: str):
        """Retrieves the logged normalization parameters from MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run_id: ID of the MLflow run.
            artifact_path: Path to the artifact directory.
        """
        # data_storage points at artifact_path/<run_id>/artifacts
        data_storage = get_run_artifact_storage(mlflow_resource, run_id)
        return NormalizationParameters.load(data_storage, subdir=model_name)

    def log_preprocessing(self, preprocessing: PreprocessingParameters, mlflow_resource: mlflow):
        """Logs the preprocessing parameters to MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run: Active MLflow run.
            artifact_path: Path to the artifact directory.

        """
        data_storage = get_run_artifact_storage(mlflow_resource, self.model_id)
        preprocessing.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_preprocessing(cls, mlflow_resource: mlflow, run_id: str, model_name: str):
        """Retrieves the logged preprocessing parameters from MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run_id: ID of the MLflow run.
            artifact_path: Path to the artifact directory.
        """
        # data_storage points at artifact_path/<run_id>/artifacts
        data_storage = get_run_artifact_storage(mlflow_resource, run_id)
        return PreprocessingParameters.load(data_storage, subdir=model_name)

    def log_model_specifics(self, mlflow_resource: mlflow):
        """Logs model-specific parameters to MLflow at the end of the training run.

        Args:
            mlflow_resource: MLflow client instance.
        """
        if hasattr(self, "normalization") and self.normalization is not None:
            self.log_normalization(self.normalization, mlflow_resource)
        if hasattr(self, "preprocessing") and self.preprocessing is not None:
            self.log_preprocessing(self.preprocessing, mlflow_resource)

    @classmethod
    def get_model_params(
        cls,
        mlflow_resource: mlflow,
        model_name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
    ) -> dict[str, Any]:
        """Retrieves the parameters logged during the MLflow run.

        Args:
            mlflow_resource (mlflow): MLflow client instance.
            model_name (str): Name of the model.
            run_id (str): ID of the MLflow run.
            version (Optional[int]): Version of the model.

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        run = get_model_run(mlflow_resource, run_id, model_name, version)
        params = run.data.params

        params["model_id"] = run.info.run_id
        if version > 0:
            params["version"] = version

        try:
            params["normalization"] = cls.get_logged_normalization(
                mlflow_resource=mlflow_resource, run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No normalization parameters were logged for this model")

        try:
            params["preprocessing"] = cls.get_logged_preprocessing(
                mlflow_resource=mlflow_resource, run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No preprocessing parameters were logged for this model")

        return params
