"""
Utility functions for logging and managing MLflow experiments.
"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Optional

import mlflow
import pandas as pd
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.fingerprint.ops.normalization import NormalizationParameters
from flowanalyzer.fingerprint.ops.postprocessing import PostprocessingParameters
from flowanalyzer.utils.mlflowutils import (
    get_model_run,
    get_run_artifact_storage,
    set_run_name,
    str_to_bool,
)


class VersionedAbstractModel(ABC, mlflow.pyfunc.PythonModel):
    """Mixin class for the AbstractModelBase to enable standardized model logging of Python models
    via MLflow. Relies on the attributes of the AbstractModelBase for some of its functionality.
    """

    @contextmanager
    def log_training(self, mlflow_resource: mlflow, params: dict[str, str], tags: dict[str, str]):
        """Logs the model to MLflow. This is the standard logging which should be extended for
        special needs of the model

        Args:
            mlflow_resource: MLflow client instance.
            params: Dictionary of parameters to log.
            tags: Dictionary of tags to log.
        """

        with mlflow_resource.start_run() as run:
            set_run_name(mlflow_resource=mlflow_resource, run=run)
            self.model_id = run.info.run_id
            mlflow_resource.set_tags(tags)
            mlflow_resource.set_tag("mlflow.source.name", tags["code_version"])
            mlflow_resource.log_params(params)
            mlflow_resource.set_experiment_tags(tags)
            try:
                yield run
            finally:
                if hasattr(self, "normalization") and self.normalization is not None:
                    self.log_normalization(self.normalization, mlflow_resource)
                if hasattr(self, "postprocessing") and self.postprocessing is not None:
                    self.log_postprocessing(self.postprocessing, mlflow_resource)

    @abstractmethod
    def log_model(
        self,
        mlflow_resource: mlflow,
        input: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            input: Input tensor to log.
            artifact_path: Optional path to the model file within the MLflow artifact store.
        """
        raise NotImplementedError("log_model() must be implemented in model subclasses.")

    def log_normalization(self, normalization: NormalizationParameters, mlflow_resource: mlflow):
        """Logs the normalization parameters to MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run: Active MLflow run.
            artifact_path: Path to the artifact directory.

        """
        data_storage = get_run_artifact_storage(mlflow_resource, self.model_id)
        normalization.save(data_storage, subdir=self.name)

    def log_postprocessing(self, postprocessing: PostprocessingParameters, mlflow_resource: mlflow):
        """Logs the postprocessing parameters to MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run: Active MLflow run.
            artifact_path: Path to the artifact directory.

        """
        data_storage = get_run_artifact_storage(mlflow_resource, self.model_id)
        postprocessing.save(data_storage, subdir=self.name)

    @classmethod
    def get_logged_postprocessing(cls, mlflow_resource: mlflow, run_id: str, model_name: str):
        """Retrieves the logged postprocessing parameters from MLflow.

        Args:
            mlflow_resource: MLflow client instance.
            run_id: ID of the MLflow run.
            artifact_path: Path to the artifact directory.
        """
        # data_storage points at artifact_path/<run_id>/artifacts
        data_storage = get_run_artifact_storage(mlflow_resource, run_id)
        return PostprocessingParameters.load(data_storage, subdir=model_name)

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

    @abstractmethod
    def _to_params_dict(self):
        """
        Converts all model parameters to a flat dictionary.
        """
        raise NotImplementedError("_to_params_dict() must be implemented in subclasses.")

    @classmethod
    @abstractmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id of the mlflow run the trained model was trained in (equals its model_id)
        or the name the model was registered with and the version.

        Args:
            mlflow_resource (mlflow): MLflow client instance.
            run_id (Optional[str]): ID of the MLflow run.
            registered_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.

        """

        raise NotImplementedError("get_model() has to be implemented in the models")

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

        params = {}
        sampling = {}
        cleaning = {}

        run = get_model_run(mlflow_resource, run_id, model_name, version)

        for key, value in run.data.params.items():
            if key.startswith("sampling_"):
                sampling[key.replace("sampling_", "")] = (
                    str_to_bool(value) if key == "sampling_save" else int(value)
                )
            elif key.startswith("cleaning_"):
                cleaning[key.replace("cleaning_", "")] = (
                    str_to_bool(value) if key == "cleaning_interpolate" else value
                )
            else:
                params[key] = value

        params["model_id"] = run.info.run_id
        params["sampling"] = sampling
        params["cleaning"] = cleaning
        if version > 0:
            params["version"] = version

        try:
            params["normalization"] = cls.get_logged_normalization(
                mlflow_resource=mlflow_resource, run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No normalization parameters were logged for this model")

        try:
            params["postprocessing"] = cls.get_logged_postprocessing(
                mlflow_resource=mlflow_resource, run_id=run.info.run_id, model_name=params["name"]
            )
        except FileNotFoundError:
            print("No postprocessing parameters were logged for this model")

        return params

    def log_input_bscans(self, bscans: list[BScan], mlflow_resource: mlflow, name: str = "bscans"):
        """
        Logs the input BScans to MLflow during a training run.

        Args:
            bscans: List of BScan objects to log.
            mlflow_resource: MLflow client instance.
            name: Name for the logged input.
        """

        df = pd.DataFrame([bscan.to_dict() for bscan in bscans])
        df_reduced = (
            df.groupby("filepath")
            .agg(
                storage_base_path=("storage_base_path", "first"),
                filename=("filename", "first"),
                number_BScans=("filepath", "count"),
                start_timestamp=("timestamp", "min"),
                end_timestamp=("timestamp", "max"),
                measurement_names=("measurement_names", "first"),
            )
            .reset_index()
        )
        # Remove 'timestamp' column if present.
        if "timestamp" in df_reduced.columns:
            df_reduced = df_reduced.drop(columns=["timestamp"])

        mlflow_resource.log_input(mlflow_resource.data.from_pandas(df_reduced, name=name))
        mlflow_resource.log_table(df_reduced, artifact_file=f"input_datasets/{name}.json")
