"""VersionedModel as base class for MLflow model versioning of all models inhereting from it"""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Any, Optional

import mlflow
import pandas as pd
import torch

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.mlflowutils import get_model_run, set_run_name


class VersionedModel(ABC):
    """Abstract base class for all versionised models."""

    model_id: str
    name: str
    version: int
    model_class: str

    def __init__(
        self,
        name: Optional[str] = None,
        model_id: Optional[str] = None,
        version: Optional[int] = 0,
        **kwargs,
    ):
        """
        Initializes the base model.

        Args:
            name (str): Name of the model.
            model_id (str): Unique identifier for the model.
            version (str): Version of the model defaults to 0 for a newly intialised model
        """
        self.model_id = model_id
        self._set_name(name)
        self.version = int(version)
        self.model_class = self.type
        self._initialize_model(**kwargs)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initializes the model. Here you can add model-specific parameters. These model specific
        parameters have to be considered in the
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    def to_params_dict(self, exclude: list[str] = []) -> dict:
        """
        Converts all model parameters to a flat dictionary, flattening nested dicts of any depth.
        Args:
            exclude (list[str]): List of parameter names to exclude from the dictionary.
        """

        def flatten_dict(subdict: dict, parent_key=""):
            items = {}
            for k, v in subdict.items():
                new_key = f"{parent_key}_{k}" if parent_key else k
                if isinstance(v, dict):
                    items.update(flatten_dict(v, new_key))
                else:
                    items[new_key] = v
            return items

        params = {}
        for key, value in self.__dict__.items():
            if key not in exclude:
                if isinstance(value, dict):
                    params.update(flatten_dict(value, key))
                else:
                    params[key] = value
        return params

    @property
    def type(self) -> str:
        """
        Returns the type of the model.
        """
        return self.__class__.__name__

    def _set_name(self, name: Optional[str] = None) -> str:
        """
        Builds and returns the model name.

        """
        if name:
            self.name = name
        else:
            self.name = self.type

    @contextmanager
    def log_training(self, mlflow_resource: mlflow, params: dict[str, str], tags: dict[str, str]):
        """Logs the model to MLflow. This is the standard logging which should be extended for
        special needs of the model

        Args:
            mlflow_resource: MLflow client instance.
            params: Dictionary of parameters to log. Typically the model hyperparameters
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
                self.log_model_specifics(mlflow_resource=mlflow_resource)

    @abstractmethod
    def log_model_specifics(self, mlflow_resource: mlflow):
        """Logs model-specific parameters to MLflow at the end of the run.
        Override this method in subclasses if needed.

        Args:
            mlflow_resource: MLflow client instance.
        """
        pass

    @classmethod
    @abstractmethod
    def get_model_params(
        cls,
        mlflow_resource: mlflow,
        model_name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
    ) -> dict[str, Any]:
        """Retrieves the model parameters logged during the MLflow run.
        This method has to be adjusted in submodels to correctly retreive more complex parameter
        structures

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

        return params

    @abstractmethod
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
        raise NotImplementedError("log_model() must be implemented in model subclasses.")

    @classmethod
    @abstractmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        artifact_path: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id of the mlflow run the trained model was trained in (equals its model_id)
        or the name the model was registered with and the version.

        Args:
            mlflow_resource (mlflow): MLflow client instance.
            run_id (Optional[str]): ID of the MLflow run.
            artifact_path (str): Path to the model artifact in the run
            registered_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.
        """
        raise NotImplementedError("get_model() has to be implemented in the models")

    @staticmethod
    def log_input(
        # TODO: add input list to log model input
        input_list: list[BScan] | list[Embedding],
        mlflow_resource: mlflow,
        name: str = "input_files",
    ):
        """
        Logs the input BScans or Embeddings to MLflow during a training run in a
        tabular form.

        Args:
            input_list: List of BScan objects or Embedding objects to log.
            mlflow_resource: MLflow client instance.
            name: Name for the logged input.
        """

        # Handle both BScan and Embedding objects
        if not input_list:
            return  # Early return for empty list

        # Check the type of the first object to determine how to process the list
        first_object = input_list[0]

        if isinstance(first_object, BScan):
            # Process BScan objects (original logic)
            df = pd.DataFrame([bscan.to_dict() for bscan in input_list])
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
        elif isinstance(first_object, Embedding):
            # Process Embedding objects
            df = pd.DataFrame([embedding.to_dict() for embedding in input_list])
            # Embeddings might have different aggregation logic
            df_reduced = (
                df.groupby("filepath")
                .agg(
                    storage_base_path=("storage_base_path", "first"),
                    filename=("filename", "first"),
                    number_embeddings=("filepath", "count"),
                    start_timestamp=("timestamp", "min"),
                    end_timestamp=("timestamp", "max"),
                )
                .reset_index()
            )
        else:
            raise TypeError(
                f"Unsupported object type: {type(first_object)}. "
                f"Expected BScan or Embedding objects."
            )

        # Remove 'timestamp' column if present.
        if "timestamp" in df_reduced.columns:
            df_reduced = df_reduced.drop(columns=["timestamp"])

        mlflow_resource.log_input(mlflow_resource.data.from_pandas(df_reduced, name=name))
        mlflow_resource.log_table(df_reduced, artifact_file=f"input_datasets/{name}.json")
