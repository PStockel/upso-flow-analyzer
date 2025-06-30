"""Base encoder model class and functionalities"""

import os
from abc import abstractmethod

import numpy as np
import torch
import torchvision

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.model.basemodel import BasePytorchModel
from flowanalyzer.utils.filenames import Filenames


class BaseEncoder(BasePytorchModel):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    commit_hash: str

    def __init__(self, id: str, model_type: str):
        """
        Initializes the encoder with an ID and model type.

        Args:
            id (str): Unique identifier for the encoder.
            model_type (str): Type of the model.
        """

        super().__init__(id=id, model_type=model_type)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._initialize_encoder()

        param_dict = np.load(
            os.path.join(self.dir, Filenames.model_parameters), allow_pickle=True
        ).item()
        self.commit_hash = param_dict["commit_hash"]

    def _initialize_encoder(self):
        """
        Initializes the encoder model.
        This method should be overridden in subclasses to load specific model weights or
        configurations.
        """
        # todo: Implement load_weights function to handle custom weights loading
        self.encoder = torchvision.models.resnet50(weights="DEFAULT")
        self.encoder.eval()
        self.encoder.to(self.device)

    @abstractmethod
    def encode_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Encodes a list of BScans into a list of embeddings.
        BScans should be preprocessed before encoding.

        Args:
            bscans (list[BScan]): List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """

    @abstractmethod
    def normalize_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Normalizes a list of BScans.

        Args:
            bscans (list[BScan]): List of BScan objects to normalize.

        Returns:
            List[BScan]: List of normalized BScans.
        """

    @abstractmethod
    def preprocess_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Preprocesses a list of BScans.

        Args:
            bscans (list[BScan]): List of BScan objects to preprocess.

        Returns:
            List[BScan]: List of preprocessed BScans.
        """

    @abstractmethod
    def postprocess_embeddings(self, embeddings: list[Embedding]) -> list[Embedding]:
        """
        Postprocesses a list of embeddings.

        Args:
            embeddings (list[Embedding]): List of embeddings to postprocess.

        Returns:
            List[Embedding]: List of postprocessed embeddings.
        """
