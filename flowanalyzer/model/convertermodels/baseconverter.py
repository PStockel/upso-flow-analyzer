"""Base converter model class and functionalities. A converter model is either an encoder or
a decoder."""

from abc import ABC
from typing import Optional

import mlflow
import torch

from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.model.versioning import ensure_converter_backwards_compatibility
from flowanalyzer.utils.mlflowutils import clean_artifact_path, get_model_version


class BaseConverterModel(torch.nn.Module, VersionedModel, ABC):
    """
    Base class for pytorch based converter models like encoders and decoders.
    Encoders are used to convert data into a format suitable for training models.
    Decoders are used to convert encoded data back into its original format.
    These models are inherited from torch.nn.Module and VersionedModel.
    Any BaseConverterModel can log itself using the mlflow.pytorch flavor. The complete
    model then can be retrieved from the model registry.
    """

    device: torch.device
    model: torch.nn.Module

    def __init__(
        self,
        name: Optional[str] = None,
        run_id: Optional[str] = None,
        version: Optional[int] = 0,
        **kwargs,
    ):
        """
        Initializes the base model with a weight path.

        Args:
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            model_name (str): Name of the model which will be used for logging.
            version (int): Version of the model defaults to 0 for a newly initialized model
            **kwargs: Additional keyword arguments for model initialization.
        """

        torch.nn.Module.__init__(self)
        VersionedModel.__init__(self, name=name, run_id=run_id, version=version, **kwargs)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.eval()
        self.to(self.device)

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Applying the model to the input tensor.

        Args:
            input_tensor: Input tensor

        Returns:
            Model output tensor
        """

        return self.model(input_tensor)

    @classmethod
    def get_model(
        cls,
        run_id: Optional[str] = None,
        artifact_path: Optional[str] = None,
        registered_model_name: Optional[str] = None,
        version: Optional[int] = 0,
    ):
        """Gets a logged or registered Pytorch Model from mlflow.
        Converts the loaded model into the current class instance.

        Args:
            run_id (str): Unique identifier of the run the model was trained in.
            artifact_path (str): Path to the model artifact in the run
            registered_model_name (str): Name the model was registered with
            version (int): Version of the registered model
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if run_id and artifact_path:
            clean_artifact_path(artifact_path)
            loaded_model_instance = mlflow.pytorch.load_model(
                f"runs:/{run_id}/{artifact_path}", map_location=device
            )
            loaded_model_instance.run_id = run_id
        elif registered_model_name and version > 0:
            loaded_model_instance = mlflow.pytorch.load_model(
                f"models:/{registered_model_name}/{version}", map_location=device
            )
            model_version = get_model_version(registered_model_name, version)
            loaded_model_instance.version = model_version.version
            loaded_model_instance.run_id = model_version.run_id
        else:
            raise ValueError(
                "Either run_id and artifact_path or registered_model_name and version must be "
                "provided."
            )

        loaded_model_instance.model.eval()
        params = loaded_model_instance.__dict__.copy()
        params = ensure_converter_backwards_compatibility(params)
        model_instance = cls(**params)
        model_instance.model.load_state_dict(loaded_model_instance.model.state_dict())
        model_instance.eval()
        return model_instance

    def log_model(  # TODO: do this in function instead? Where is this used?
        self,
        input_tensor: Optional[torch.Tensor] = None,
        output_tensor: Optional[torch.Tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
            input_tensor (Optional[torch.Tensor]): Optional Input tensor to log to provide
                model signature in mlflow.
            output_tensor (Optional[torch.Tensor]): Optional Output tensor to log to provide
                model signature in mlflow.
            artifact_path (Optional[str]): Optional path to the model file within
                the MLflow artifact store.

        """
        # TODO: this is used after the training. Is this necessary to log the model signature?
        signature = None
        if input_tensor is not None and output_tensor is not None:
            signature = mlflow.models.infer_signature(
                model_input=input_tensor.detach().cpu().numpy().astype("float64"),
                model_output=output_tensor.detach().cpu().numpy().astype("float64"),
            )

        artifact_path = clean_artifact_path(artifact_path) if artifact_path else None

        mlflow.pytorch.log_model(self, artifact_path or self.name, signature=signature)
