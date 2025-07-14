"""Base encoder model class and functionalities"""

import os
from abc import abstractmethod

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
        Initializes the encoder with an ID, model type, and optional weights path.

        Args:
            id (str): Unique identifier for the encoder.
            model_type (str): Type of the model.
            weights_path (str): Path to the weights file. If None, default weights are used.
        """

        super().__init__(id=id, model_type=model_type)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._initialize_encoder()

    def _initialize_encoder(self):
        """
        Initializes the encoder model.
        This method should be overridden in subclasses to load specific model weights or
        configurations.
        """
        # todo: Implement load_weights function to handle custom weights loading
        self.encoder = torchvision.models.resnet50(weights="DEFAULT")
        self._save()
        self.encoder.eval()
        self.encoder.to(self.device)

    def _save(self):
        """
        Save the encoder weights to a file.
        This method should be called after training or initializing the encoder.
        """
        torch.save(
            self.encoder.state_dict(),
            os.path.join(self.dir, Filenames.encoder_weights),
        )

    @abstractmethod
    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Embeds a list of BScans into a list of embeddings.
        BScans should be preprocessed before encoding.

        Args:
            bscans (list[BScan]): List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """
