"""Module for Base model classes."""

from pathlib import Path

import torch

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.file import ModelFile
from flowanalyzer.utils.filenames import Filenames


class BaseModel:
    """Base class for models."""

    id: str
    type: str
    file: ModelFile

    def __init__(self, model_storage: DataStorage, model_id: str, model_type: str):
        """
        Initializes the base model.

        Args:
            model_storage (DataStorage): Storage instance for the model.
            model_id (str): Unique identifier for the model.
            model_type (str): Type of the model.
        """
        self.id = model_id
        self.type = model_type
        self.file = ModelFile(filepath=self.get_path(), model_storage=model_storage)

    def get_path(self) -> Path:
        """
        Returns the directory path for the model.

        Returns:
            str: The directory path for the model.
        """
        return Path(*[self.id, Filenames.encoder_weights])


class BasePytorchModel(BaseModel):
    """Base class for PyTorch models."""

    device: torch.device
    encoder: torch.nn.Module
