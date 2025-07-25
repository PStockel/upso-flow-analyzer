"""Encoder for ResNet models."""

from typing import Optional

import numpy as np
import torch
import torchvision as tv

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.baseencoder import BaseConverterModel


class ResNetEncoder(BaseConverterModel):
    """
    ResNet class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization.
        """

        resnet = tv.models.resnet18(weights="DEFAULT")
        self.model = torch.nn.Sequential(*(list(resnet.children())[:-1]))

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        return self.model(x)


class ResNetAutoEncoder(BaseAutoEncoder):
    """Encoder for ResNet Encoder models."""

    def __init__(
        self,
        id: str,
        model_type: str,
        encoder_weights_path: str,
        decoder_weights_path: Optional[str] = None,
    ):
        """
        Initializes the ResNetEncoder with a ResNet model.

        Args:
            id (str): Unique identifier for the model.
            model_type (str): Type of the model, should be "ResNet".
            encoder_weights_path (str): Path to the encoder weights file.
            decoder_weights_path (str): Path to the decoder weights file.
                ResNet does not use a decoder, so this can be None.
        Raises:
            ValueError: If the model_type is not "ResNet".
        """

        if model_type.lower() != "resnet":
            raise ValueError(
                f"Model type {model_type} is not supported for ResNetEncoder. Only for 'ResNet'."
            )

        super().__init__(
            id=id,
            model_type=model_type,
            encoder_weights_path=encoder_weights_path,
            decoder_weights_path=decoder_weights_path,
        )

        self.transform = tv.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

    def _initialize_model(
        self, encoder_weights_path: str, decoder_weights_path: Optional[str] = None, **kwargs
    ):
        """
        Initialize the encoder model. This method is called in the initialization.
        Note: ResNet does not use a decoder, so decoder_weights_path is not used.

        Args:
            encoder_weights_path (str): Path to the encoder weights file.
            decoder_weights_path (str): Path to the decoder weights file. Not used for ResNet.
        """

        self.encoder = ResNetEncoder(weights_path=encoder_weights_path)

    def train(self, bscans: list[BScan], epochs: int, batch_size: int, learning_rate: float):
        """
        In case of pretrained ResNet, no training is required and the downloaded weights are saved.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
        """

        raise Exception("Training of ResNet not implemented; use different model for training.")

    def get_channeled_bscan(self, bscan: BScan) -> BScan:
        """
        Creates a single-channeled BScan.
        Args:
            bscan: BScan object to encode.
        Returns:
            BScan: A single channeled BScan.
        """
        bscan_shape = bscan.scan_data.shape

        current_scan_data = np.empty((bscan_shape[0], 3, bscan_shape[1], bscan_shape[2]))

        current_scan_data[:, 0, :, :] = np.abs(bscan.scan_data)
        current_scan_data[:, 1, :, :] = np.real(bscan.scan_data)
        current_scan_data[:, 2, :, :] = np.imag(bscan.scan_data)

        return BScan(
            timestamp=bscan.timestamp,
            scan_data=current_scan_data,
            ascan_sampling_time=bscan.ascan_sampling_time,
            scr_file=bscan.scr_file,
            measurement_names=bscan.measurement_names,
        )

    def get_bscan_embedding(self, bscan: BScan) -> Embedding:
        """
        Creates a single embedding for a BScan using the encoder model.

        Args:
            bscan: BScan object to encode.

        Returns:
            Embedding: A single embedding for a BScan using the encoder model.
        """
        bscan_transformed = torch.tensor(
            bscan.scan_data, dtype=torch.float, device=self.encoder.device
        )

        bscan_transformed = self.transform(bscan_transformed)

        embedding_data = self.encoder(bscan_transformed)
        embedding_data = embedding_data.squeeze(-1).squeeze(-1).detach().cpu().numpy()

        return Embedding(
            timestamp=bscan.timestamp, embedding_data=embedding_data, scr_file=bscan.scr_file
        )
