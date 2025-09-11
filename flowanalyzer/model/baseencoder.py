"""Base encoder model class and functionalities"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import torch

from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.versioning.pytorchmodule import VersionedPytorchModule


class BaseConverterModel(torch.nn.Module, VersionedPytorchModule):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    name: str
    model_id: str
    version: int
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
        self.model_id = model_id
        self._set_name(name)
        self.version = int(version)
        self.model_class = self.type
        super().__init__()
        self._initialize_model(**kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.eval()
        self.model.to(self.device)

    @property
    def type(self) -> str:
        """
        Returns the type of the model.
        """
        return self.__class__.__name__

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

    def _set_name(self, name: Optional[str] = None) -> str:
        """
        Returns the model name.

        Args:
            name (str | None): Name of the model.

        """
        if name:
            self.name = name
        else:
            self.name = self.type


class BaseEncoderModel(BaseConverterModel, ABC):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def get_path(self) -> Path:
        """
        Returns the directory path for the model (weight file).

        Returns:
            Path: Path to the model (weight .pth file).
        """

        return Path(
            *[
                self.model_id,
                Dirnames.mlflow_artifact,
                self.name,
                Dirnames.mlflow_artifact_data,
                Filenames.mlflow_model_file,
            ]
        )


class BaseDecoderModel(BaseConverterModel, ABC):
    """
    Base class for decoder models.
    Decoders are used to convert encoded data back into its original format.
    """

    def get_path(self) -> Path:
        """
        Returns the directory path for the model (weight file).

        Returns:
            Path: Path to the model (weight file).
        """
        return Path(
            *[
                self.model_id,
                Dirnames.mlflow_artifact,
                self.name,
                Dirnames.mlflow_artifact_data,
                Filenames.mlflow_model_file,
            ]
        )
