"""VersionedModel as base class for MLflow model versioning of all models inhereting from it"""

from abc import ABC, abstractmethod
from typing import Any

import torch

from flowanalyzer.utils.mlflowutils import get_model_run


class VersionedModel(ABC):
    """Abstract base class for all versioned models."""

    run_id: str
    name: str
    registered_name: str
    version: int
    model_class: str

    def __init__(
        self,
        name: str | None = None,
        registered_name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        **kwargs,
    ):
        """
        Initializes the base model.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (str): Version of the model defaults to 0 for a newly initialized model
        """
        self.run_id = run_id
        self.model_class = self.__class__.__name__
        # TODO: remove model name and use model_class everywhere
        self.name = name if name else self.model_class
        self.registered_name = registered_name if registered_name else self.model_class
        self.version = int(version)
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
        Is mainly used to log attributes of a VersionedModel as params to MLflow.

        Args:
            exclude (list[str]): List of parameter names to exclude from the dictionary.
        Returns:
            dict: Dictionary of model parameters.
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

    def log_model_specifics(self):  # TODO: separate to non-model function?
        """
        Logs model-specific parameters to MLflow at the end of the run.
        Override this method in subclasses if needed.
        """
        pass

    @classmethod
    def get_model_params(  # TODO: separate to non-model function?
        cls,
        model_name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
    ) -> dict[str, Any]:
        """Retrieves the model parameters logged during the MLflow run.
        This method has to be adjusted in submodels to correctly retreive more complex parameter
        structures

        Args:
            model_name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (Optional[int]): Version of the model.

        Returns:
            dict[str, Any]: Dictionary of model parameters.
        """

        run = get_model_run(run_id, model_name, version)
        params = run.data.params

        params["run_id"] = run.info.run_id
        if version > 0:
            params["version"] = version

        return params

    @abstractmethod
    def log_model(  # TODO: why subclass specific?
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
        raise NotImplementedError("log_model() must be implemented in model subclasses.")

    @classmethod
    @abstractmethod
    def get_model(  # TODO: this is very different for every model class->can this be more general?
        cls,
        run_id: str | None = None,
        artifact_path: str | None = None,
        registered_model_name: str | None = None,
        version: int = 0,
    ):
        """Retrieves a logged or registered model from MLflow. Requires either the
        run_id of the mlflow run the trained model was trained in (equals its run_id)
        or the name the model was registered with and the version.

        Args:
            run_id (Optional[str]): Unique identifier of the MLFlow run the model was trained in.
            artifact_path (str): Path to the model artifact in the run
            registered_model_name (Optional[str]): Name of the registered model.
            version (Optional[int]): Version of the model.
        """
        raise NotImplementedError("get_model() has to be implemented in the models")
