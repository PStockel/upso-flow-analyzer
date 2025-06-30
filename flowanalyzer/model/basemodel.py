"""Module for Base model classes."""

from os.path import join

import torch

from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


class BaseModel:
    """Base class for models."""

    id: str
    type: str
    dir: str

    def __init__(self, id: str, model_type: str):
        """
        Initializes the base model with an ID, type, and directory.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model.
        """
        self.id = id
        self.type = model_type
        self.dir = join(get_data_path(subdir=Dirnames.model, create=False), id)


class BasePytorchModel(BaseModel):
    """Base class for PyTorch models."""

    device: torch.device
    encoder: torch.nn.Module
