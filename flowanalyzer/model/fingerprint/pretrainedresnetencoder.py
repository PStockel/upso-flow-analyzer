"""Resnet encoder model that was pretrained on ImageNet."""

import numpy as np
import torch
import torchvision as tv
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.convertermodels.pretrainedresnetencoder import PretrainedResNetEncoder
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


class PretrainedResNetAutoEncoder(BaseAutoEncoder):
    """Resnet encoder model that was pretrained on ImageNet."""

    encoder: PretrainedResNetEncoder
    decoder: None
    encoder_cls = PretrainedResNetEncoder
    decoder_cls = None

    transform: torch.nn.Module
    resnet_type: str
    weights: str | None

    """
    Initializes the ResNetEncoder with a ResNet model.
    ResNet is a pretrained model, so no training is required.
    Only encoders are used, no decoders.

    Args:
        storage (DataStorage): Storage instance for the model.
        run_id (str): Unique identifier for the model.
    """

    def _initialize_model(self, **kwargs):
        """
        Initialize the encoder model. This method is called in the initialization.
        Note: ResNet does not use a decoder, so decoder_weights_path is not used.
        """

        self.resnet_type = kwargs.get(
            "resnet_type", "resnet18"
        )  # e.g., "resnet18", "resnet34", "resnet50"
        self.weights = kwargs.get("weights", "DEFAULT")  # e.g., "DEFAULT" or None

        self.encoder = PretrainedResNetEncoder(
            version=self.version,
            run_id=self.run_id,
            **kwargs,
        )

        # Get normalization config from kwargs if present
        transform_config = kwargs.get("transform_normalisation", {})
        mean = transform_config.get("mean", [0.485, 0.456, 0.406])
        std = transform_config.get("std", [0.229, 0.224, 0.225])

        self.transform = tv.transforms.Normalize(mean=mean, std=std)

    def train(
        self,
        bscans: list[BScan],
        epochs: int,
        batch_size: int,
        learning_rate: float,
        tags: dict[str, str],
    ):
        """
        In case of pretrained ResNet, no training is required and the downloaded weights are saved.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            tags: Tags to associate with the training run
        """

        raise NotImplementedError(
            "Training of ResNet not implemented; use different model for training."
        )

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

    def get_input_bscan_tensor(self, bscan: BScan) -> torch.Tensor:
        """
        Transforms a BScan into a tensor suitable for being input to the model.
        Args:
            bscan: BScan object to transform.
        Returns:
            torch.Tensor: BScan tensor ready for input to the model.
        """

        bscan_transformed = torch.tensor(
            bscan.scan_data, dtype=torch.float, device=self.encoder.device
        )

        bscan_transformed = self.transform(bscan_transformed)

        return bscan_transformed

    def get_bscan_embedding(self, bscan: BScan) -> Embedding:
        """
        Creates a single embedding for a BScan using the encoder model.

        Args:
            bscan: BScan object to encode.

        Returns:
            Embedding: A single embedding for a BScan using the encoder model.
        """
        bscan_transformed = self.get_input_bscan_tensor(bscan=bscan)
        embedding_data = self.encoder(bscan_transformed)
        embedding_data = embedding_data.squeeze(-1).squeeze(-1).detach().cpu().numpy()

        return Embedding(
            timestamp=bscan.timestamp, embedding_data=embedding_data, source_file=bscan.source_file
        )

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Forward method of AutoEncoder.

        Args:
            input_tensor: Input tensor

        Returns:
            Model output tensor
        """
        return self.encoder(input_tensor)

    @staticmethod
    def collate_bscans(
        batch: list[BScan],
    ) -> dict:
        """
        Collate a list of BScan data objects into a batched tensor.
        This method is not implemented for pretrained ResNet.

        Args:
            batch: List of BScan objects to collate.

        Raises:
            NotImplementedError: If this method is not implemented.
        """
        raise NotImplementedError(
            "'collate_bscans' method of ResNet not implemented; use different model."
        )

    def _calculate_loss_dict(
        self,
        data_loader: DataLoader,
    ) -> dict[str, float]:
        """
        Calculate the loss_dict over a given data loader.

        Args:
            data_loader: DataLoader for the dataset.

        Returns:
            dict[str, float]: A dictionary containing the losses
                over the dataset.
        """
        raise NotImplementedError(
            "'_calculate_loss_dict' method of ResNet not implemented; use different model."
        )
