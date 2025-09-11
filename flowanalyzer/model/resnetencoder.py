"""Encoder for ResNet models."""

import mlflow
import numpy as np
import torch
import torchvision as tv

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.baseencoder import BaseEncoderModel


class ResNetEncoder(BaseEncoderModel):
    """
    ResNet class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization.
        """
        resnet_type = kwargs.get(
            "resnet_type", "resnet18"
        )  # e.g., "resnet18", "resnet34", "resnet50"
        weights = kwargs.get("weights", "DEFAULT")  # e.g., "DEFAULT" or None

        resnet_class = getattr(tv.models, resnet_type)
        resnet = resnet_class(weights=weights)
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

    encoder: ResNetEncoder
    encoder_cls = ResNetEncoder
    decoder_cls = None

    """
    Initializes the ResNetEncoder with a ResNet model.
    ResNet is a pretrained model, so no training is required.
    Only encoders are used, no decoders.

    Args:
        storage (DataStorage): Storage instance for the model.
        model_id (str): Unique identifier for the model.
        model_type (str): Type of the model, should be "ResNet".
    Raises:
        ValueError: If the model_type is not "ResNet".
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the encoder model. This method is called in the initialization.
        Note: ResNet does not use a decoder, so decoder_weights_path is not used.
        """

        self.encoder = ResNetEncoder(
            version=self.version,
            model_id=self.model_id,
            **kwargs,
        )

        # Get normalization config from kwargs if present
        transform_config = kwargs.get("transform_normalisation", {})
        mean = transform_config.get("mean", [0.485, 0.456, 0.406])
        std = transform_config.get("std", [0.229, 0.224, 0.225])

        self.transform = tv.transforms.Normalize(mean=mean, std=std)

    def train(  # noqa: PLR0913
        self,
        bscans: list[BScan],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        mlflow_resource: mlflow,
        tags: dict[str, str],
    ):
        """
        In case of pretrained ResNet, no training is required and the downloaded weights are saved.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            mlflow_resource: MLflow client instance
            tags: Tags to associate with the training run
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
            source_file=bscan.source_file,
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

        embedding_data = self.forward(bscan_transformed)
        embedding_data = embedding_data.squeeze(-1).squeeze(-1).detach().cpu().numpy()

        return Embedding(
            timestamp=bscan.timestamp, embedding_data=embedding_data, source_file=bscan.source_file
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of AutoEncoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        encoded = self.encoder(x)
        return encoded
