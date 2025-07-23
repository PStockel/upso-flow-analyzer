"""Encoder for ResNet models."""

import numpy as np
import torch
import torchvision as tv

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.model.baseencoder import BaseAutoEncoder, BaseEncoder


class ResNetEncoder(BaseEncoder):
    """
    ResNet class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def __init__(self):
        """
        Initializes the ResNetEncoder model.
        """

        super().__init__()
        resnet = tv.models.resnet18(weights="DEFAULT")
        self.encoder_model = torch.nn.Sequential(*(list(resnet.children())[:-1]))

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        return self.encoder_model(x)


class ResNetAutoEncoder(BaseAutoEncoder):
    """Encoder for ResNet Encoder models."""

    def __init__(self, id: str, model_type: str = "ResNet"):
        """
        Initializes the ResNetEncoder with a ResNet model.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model, should be "ResNet".

        """

        if model_type.lower() != "resnet":
            raise ValueError(
                f"Model type {model_type} is not supported for ResNetEncoder. Only for 'ResNet'."
            )

        super().__init__(id=id, model_type=model_type)

        self.transform = tv.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def _initialize_model(self):
        """
        Initialize the model. This method is called in the initialization.
        """

        self.encoder = ResNetEncoder()

    def train_encoder(
        self, bscans: list[BScan], epochs: int, batch_size: int, learning_rate: float
    ):
        """
        In case of pretrained ResNet, no training is required and the downloaded weights are saved.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
        """

        raise Exception("Training of ResNet not implemented; use different model for training.")

    def embed_bscans(self, bscans: list[BScan]) -> list[Embedding]:
        """
        Embeds a list of BScans into a list of embeddings using the ResNet model.

        Args:
            bscans (list[BScan]): List of BScan objects to encode.

        Returns:
            List[Embedding]: List of encoded embeddings.
        """

        self.encoder.eval()

        embeddings = []

        for bscan in bscans:
            bscan_transformed = torch.tensor(bscan.scan_data, dtype=torch.float, device=self.device)

            bscan_transformed = self.transform(bscan_transformed)

            embedding_data = self.encoder(bscan_transformed)
            embedding_data = embedding_data.squeeze(-1).squeeze(-1).detach().cpu().numpy()

            embedding = Embedding(
                timestamp=bscan.timestamp, embedding_data=embedding_data, scr_file=bscan.scr_file
            )

            embeddings.append(embedding)

        return embeddings

    def channel_bscans(self, bscans: list[BScan]) -> list[BScan]:
        """
        Transform a list of BScans into a list of appropriate input tensors for the ResNet model.

        Args:
            bscans (list[BScan]): List of BScan objects to encode.

        Returns:
            List[Bscan]: List of channeled bscans.
        """

        bscans_channeled = []

        for bscan in bscans:
            bscan_shape = bscan.scan_data.shape

            current_scan_data = np.empty((bscan_shape[0], 3, bscan_shape[1], bscan_shape[2]))

            current_scan_data[:, 0, :, :] = np.abs(bscan.scan_data)
            current_scan_data[:, 1, :, :] = np.real(bscan.scan_data)
            current_scan_data[:, 2, :, :] = np.imag(bscan.scan_data)

            bscan_channeled = BScan(
                timestamp=bscan.timestamp,
                scan_data=current_scan_data,
                ascan_sampling_time=bscan.ascan_sampling_time,
                scr_file=bscan.scr_file,
                measurement_names=bscan.measurement_names,
            )

            bscans_channeled.append(bscan_channeled)

        return bscans_channeled
