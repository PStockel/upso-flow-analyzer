"""Base class for autoencoder models."""

import os
from abc import ABC, abstractmethod

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.model.baseencoder import BaseConverterModel
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


class BaseAutoEncoder(ABC):
    """
    Base class for autoencoder models.
    AutoEncoders use an encoder and a decoder to convert data into a format suitable for training
    models.
    """

    id: str
    type: str
    dir: str
    encoder: BaseConverterModel
    decoder: BaseConverterModel

    def __init__(
        self,
        id: str,
        model_type: str,
        encoder_weights_path: str,
        decoder_weights_path: str,
        **kwargs,
    ):
        """
        Initializes the base model with an ID, type, and directory.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model.
            encoder_weights_path (str): Path to the encoder weights file.
            decoder_weights_path (str): Path to the decoder weights file.
            **kwargs: Additional parameters for the model
        """
        self.id = id
        self.type = model_type
        self.dir = os.path.join(get_data_path(subdir=Dirnames.model, create=False), id)

        self._initialize_model(
            encoder_weights_path=encoder_weights_path,
            decoder_weights_path=decoder_weights_path,
            **kwargs,
        )

    @abstractmethod
    def _initialize_model(self, encoder_weights_path: str, decoder_weights_path: str, **kwargs):
        """
        Initialize the model. This method is called in the initialization.
        """

        self.encoder = BaseConverterModel(weights_path=encoder_weights_path, **kwargs)
        self.decoder = BaseConverterModel(weights_path=decoder_weights_path, **kwargs)

    @abstractmethod
    def train(self, bscans: list[BScan], epochs: int, batch_size: int, learning_rate: float):
        """
        Train the encoder and decoder weights.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
        """

    @abstractmethod
    def get_channeled_bscan(self, bscan: BScan) -> BScan:
        """
        Creates a single-channeled BScan.
        Args:
            bscan: BScan object to encode.
        Returns:
            BScan: A single channeled BScan.
        """
        pass

    def channel_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Transform a list of BScans into a list of appropriate input
        tensors for the encoder and decoder model.
        BScans are prepared for encoding by restructuring.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[BScan]: List of channeled bscans.
        """
        bscans_channeled = []

        for bscan in bscans:
            bscan_channeled = self.get_channeled_bscan(bscan=bscan)
            bscans_channeled.append(bscan_channeled)
        return bscans_channeled

    @abstractmethod
    def get_bscan_embedding(self, bscan: BScan) -> Embedding:
        """
        Creates a single embedding for a BScan using the encoder model.

        Args:
            bscan: BScan object to encode.

        Returns:
            Embedding: A single embedding for a BScan using the encoder model.
        """
        pass

    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Transforms a list of BScans into a list of embeddings using
        the encoder model.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """

        self.encoder.eval()

        embeddings = []

        for bscan in bscans:
            embedding = self.get_bscan_embedding(bscan=bscan)

            embeddings.append(embedding)

        return embeddings
