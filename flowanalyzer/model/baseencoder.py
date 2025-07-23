"""Base encoder model class and functionalities"""

import os
from abc import abstractmethod

import torch
from git import Repo

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.locations import get_data_path


class BaseEncoder(torch.nn.Module):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    encoder_model: torch.nn.Module

    @abstractmethod
    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """


class BaseDecoder(torch.nn.Module):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    decoder_model: torch.nn.Module

    @abstractmethod
    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Decoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """


class BaseAutoEncoder:
    """
    Base class for autoencoder models.
    AutoEncoders use the BaseEncoder and BaseDecoder classes.
    """

    id: str
    type: str
    dir: str
    commit_hash: str
    device: torch.device
    encoder: BaseEncoder
    decoder: BaseDecoder

    def __init__(self, id: str, model_type: str):
        """
        Initializes the base model with an ID, type, and directory.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model.
        """
        self.id = id
        self.type = model_type
        self.dir = os.path.join(get_data_path(subdir=Dirnames.model, create=False), id)
        self.commit_hash = Repo(".").head.commit.hexsha[:7]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._initialize_model()
        if os.path.exists(os.path.join(self.dir, Filenames.encoder_weights)):
            self._load_encoder_weights()
        else:
            self._save_encoder_weights()
        self.encoder.to(self.device)

    def _initialize_model(self):
        """
        Initialize the model. This method is called in the initialization.
        """

        self.encoder = BaseEncoder()
        self.decoder = BaseDecoder()

    def _save_encoder_weights(self):
        """
        Save the encoder weights to a file.
        This method should be called after training or initializing the encoder.
        """

        torch.save(
            self.encoder.state_dict(),
            os.path.join(self.dir, Filenames.encoder_weights),
        )

    def _load_encoder_weights(self):
        """
        Initialize the autoencoder by loading the weights from a file if weights file is present.
        This method is called after the initialization of the encoder.
        """

        try:
            self.encoder.load_state_dict(
                torch.load(
                    os.path.join(self.dir, Filenames.encoder_weights),
                    weights_only=True,
                    map_location=self.device,
                )
            )
        except Exception as error:
            raise OSError("Loading pretrained encoder weights failed.") from error

    @abstractmethod
    def train_encoder(
        self, bscans: list[BScan], epochs: int, batch_size: int, learning_rate: float
    ):
        """
        Train the encoder weights. This method should be called for training.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
        """

    @abstractmethod
    def channel_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Assign bscans to input channels of encoder.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[BScan]: List of channeled bscans.
        """

    @abstractmethod
    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Embeds a list of BScans into a list of embeddings.
        BScans should be preprocessed before encoding.

        Args:
            bscans: List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """
