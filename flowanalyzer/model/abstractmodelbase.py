"""Module for Base model classes."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import torch

from flowanalyzer.fingerprint.ops.postprocessing import PostprocessingParameters
from flowanalyzer.preprocess_emat.ops.normalization import NormalizationParameters
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.versioning.abstractmodel import VersionedAbstractModel


class AbstractModelBase(VersionedAbstractModel, ABC):
    """Abstract base class for models."""

    model_id: str
    name: str
    version: int
    model_class: str

    cleaning: dict | None
    sampling: dict | None
    normalization: NormalizationParameters | None
    postprocessing: PostprocessingParameters | None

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
            model_storage (DataStorage): Storage instance for the model.
            model_id (str): Unique identifier for the model.
            model_name (str): Name of the model.
            version (str): Version of the model defaults to 0 for a newly intialised model
        """
        self.model_id = model_id
        self._set_name(name)
        self.version = int(version)
        self.normalization = kwargs.get("normalization", None)
        self.cleaning = kwargs.get("cleaning", None)
        self.sampling = kwargs.get("sampling", None)
        self.postprocessing = kwargs.get("postprocessing", None)
        self.model_class = self.type
        self._initialize_model(**kwargs)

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

    @property
    def type(self) -> str:
        """
        Returns the type of the model.
        """
        return self.__class__.__name__

    def get_path(self) -> Path:
        """
        Returns the default path to the model (weight .pth file) as it is stored by mlflow
        within the mlflow artifact location (equal to the model storage).

        Returns:
            Path: Path to the model artifacts.
        """
        return Path(
            *[
                self.model_id,
                Dirnames.mlflow_artifact,
                self.name,
            ]
        )

    def _set_name(self, name: Optional[str] = None) -> str:
        """
        Builds and returns the model name.

        """
        if name:
            self.name = name
        else:
            self.name = self.type

    def _to_params_dict(self):
        """
        Converts all model parameters to a flat dictionary.
        """
        params = {}
        for key, value in self.__dict__.items():
            if key not in ["normalization", "postprocessing"]:
                if isinstance(value, dict):
                    for subkey, subval in value.items():
                        params[key + "_" + subkey] = subval
                else:
                    params[key] = value

        return params
