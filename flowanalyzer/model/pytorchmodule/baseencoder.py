"""Base encoder model class and functionalities"""

from abc import ABC, abstractmethod
from typing import Any, Optional

import mlflow
import torch

from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.mlflowutils import clean_artifact_path, get_model_run, get_model_version


class BaseConverterModel(torch.nn.Module, VersionedModel):
    """
    Base class for pytorch based converter models like encoders and decoders.
    Encoders are used to convert data into a format suitable for training models.
    Decoders are used to convert encoded data back into its original format.
    These models inherit from torch.nn.Module and VersionedModel.
    Any BaseConverterModel can log itself using the mlflow.pytorch flavor. The complete
    model then can be retreived from the model registry.
    """

    device: torch.device
    model: torch.nn.Module

    def __init__(
        self,
        name: Optional[str] = None,
        model_id: Optional[str] = None,
        version: Optional[int] = 0,
        **kwargs,
    ):
        """
        Initializes the base model with a weight path.

        Args:
            model_id (str): Unique identifier for the model given by mlflow.
            model_name (str): Name of the model the model will be logged under
            version (int): Version of the model defaults to 0 for a newly intialised model
            **kwargs: Additional keyword arguments for model initialization.
        """

        torch.nn.Module.__init__(self)
        VersionedModel.__init__(self, name=name, model_id=model_id, version=version, **kwargs)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()
        self.to(self.device)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initializes the model.
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    @abstractmethod
    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        raise NotImplementedError("Forward method must be implemented in subclasses.")

    @classmethod
    def get_model(
        cls,
        mlflow_resource: mlflow,
        run_id: Optional[str] = None,
        artifact_path: Optional[str] = None,
        registered_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Gets a logged or registered Pytorch Model from mlflow

        Args:
            mlflow_resource (mlflow): Mlflow client
            run_id (str): ID of the MlFlow runs
            artifact_path (str): Path to the model artifact in the run
            registered_name (str): Name the model was registered with
            version (int): Version of the registered model
        """
        model_instance = None
        if run_id and artifact_path:
            clean_artifact_path(artifact_path)
            mlflow_instance = mlflow_resource.pytorch.load_model(f"runs:/{run_id}/{artifact_path}")
            mlflow_instance.model_id = run_id
        elif registered_name and version > 0:
            mlflow_instance = mlflow_resource.pytorch.load_model(
                f"models:/{registered_name}/{version}"
            )
            model_version = get_model_version(mlflow_resource, registered_name, version)
            mlflow_instance.version = model_version.version
            mlflow_instance.model_id = model_version.run_id
        else:
            raise ValueError(
                "Either run_id and artifact_path or registered_name and version must be provided."
            )

        mlflow_instance.model.eval()
        params = mlflow_instance.__dict__.copy()
        model_instance = cls(**params)
        model_instance.model.load_state_dict(mlflow_instance.model.state_dict())
        model_instance.eval()
        return model_instance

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
        signature = None
        if input_tensor is not None:
            signature = mlflow_resource.models.infer_signature(
                model_input=input_tensor.detach().cpu().numpy().astype("float64"),
                model_output=self.model(input_tensor).detach().cpu().numpy().astype("float64"),
            )

        artifact_path = clean_artifact_path(artifact_path) if artifact_path else None

        mlflow.pytorch.log_model(self, artifact_path or self.name, signature=signature)

    def log_model_specifics(self, mlflow_resource: mlflow):
        """Logs model-specific parameters to MLflow at the end of the run.
        Override this method in subclasses if needed.

        Args:
            mlflow_resource: MLflow client instance.
        """
        pass

    @classmethod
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


class BaseEncoderModel(BaseConverterModel, ABC):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """


class BaseDecoderModel(BaseConverterModel, ABC):
    """
    Base class for decoder models.
    Decoders are used to convert encoded data back into its original format.
    """
