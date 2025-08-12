"""Base class for autoencoder models."""

from abc import ABC, abstractmethod

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.baseencoder import BaseDecoderModel, BaseEncoderModel


class BaseAutoEncoder(ABC):
    """
    Base class for autoencoder models.
    AutoEncoders use an encoder and a decoder to convert data into a
    format suitable for training models.
    """

    model_id: str
    model_type: str
    model_storage: DataStorage
    encoder: BaseEncoderModel
    decoder: BaseDecoderModel

    def __init__(
        self,
        model_id: str,
        model_type: str,
        model_storage: DataStorage,
        **kwargs,
    ):
        """
        Initializes the base model with an ID, type, and directory.

        Args:
            model_id (str): Unique identifier for the model.
            model_type (str): Type of the model.
            model_storage (DataStorage): Storage instance for the model.
            **kwargs: Additional parameters for the model
        """
        self.model_id = model_id
        self.model_type = model_type
        self.model_storage = model_storage

        self._initialize_model(**kwargs)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initialize the encoder and decoder models.
        This method is called in the initialization.

        Args:
            **kwargs: Additional parameters for the encoder and decoder model.
        """

        self.encoder = BaseEncoderModel(
            model_storage=self.model_storage, model_id=self.model_id, **kwargs
        )
        self.decoder = BaseDecoderModel(
            model_storage=self.model_storage, model_id=self.model_id, **kwargs
        )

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
