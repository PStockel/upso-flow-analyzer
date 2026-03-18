"""ConvNext encoder model that was pretrained on ImageNet."""

import numpy as np
import torch
import torchvision as tv
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.convertermodels.pretrainedconvnextencoder import PretrainedConvNextEncoder
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


class PretrainedConvNextAutoEncoder(BaseAutoEncoder):
    """ConvNext encoder model that was pretrained on ImageNet."""

    encoder: PretrainedConvNextEncoder
    decoder: None
    encoder_cls = PretrainedConvNextEncoder
    decoder_cls = None

    transform: torch.nn.Module

    def _initialize_model(self, **kwargs):
        """
        Initialize the encoder model. This method is called in the initialization.
        Note: ConvNext does not use a decoder, so decoder_weights_path is not used.

        Args:
            kwargs: Keyword arguments for model initialization.
        """

        self.encoder = PretrainedConvNextEncoder(
            version=self.version,
            run_id=self.run_id,
            **kwargs,
        )

        self.decoder = None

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
        In case of pretrained ConvNext, no training is required and the downloaded
        weights are saved.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            tags: Tags to associate with the training run

        Raises:
            NotImplementedError: If this method is called, as training is not
                implemented for ConvNext.
        """

        raise NotImplementedError(
            "Training of ConvNext not implemented; use different model for training."
        )

    def get_channeled_bscan(self, bscan: BScan) -> BScan:
        """
        Creates a 3-channeled BScan.
        Args:
            bscan: BScan object to encode.
        Returns:
            BScan: A 3-channeled BScan where channel 0 is |x|, 1 is Re(x), and 2 is Im(x).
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
        with torch.inference_mode():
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
        This method is not implemented for pretrained ConvNext.

        Args:
            batch: List of BScan objects to collate.

        Raises:
            NotImplementedError: If this method is not implemented.
        """
        raise NotImplementedError(
            "'collate_bscans' method of ConvNext not implemented; use different model."
        )

    def _calculate_loss_dict(
        self,
        data_loader: DataLoader,
    ) -> dict[str, float]:
        """
        Calculate the loss_dict over a given data loader.

        Args:
            data_loader: DataLoader for the dataset.

        Raises:
            NotImplementedError: If this method is not implemented.
                ConvNext is a pretrained encoder and does not have a loss function.
        """
        raise NotImplementedError(
            "'_calculate_loss_dict' method of ConvNext not implemented; use different model."
        )
