"""Configurable AutoEncoder for ResNet models that are trained on EMAT data."""

import mlflow
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.convertermodels.configurabledecoder import ConfigurableDecoder
from flowanalyzer.model.convertermodels.configurableencoder import ConfigurableEncoder
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder


class EmatResNetAutoEncoder(BaseAutoEncoder):
    """Configurable ResNet AutoEncoder model for EMAT data."""

    input_size: tuple[int, int]
    input_channels: int
    base_channels: int
    num_stages: int
    blocks_per_stage: int
    embedding_size: int

    combines_channels: bool = True  # Whether the autoencoder combines measurements from profile
    encoder_cls = ConfigurableEncoder
    decoder_cls = ConfigurableDecoder
    encoder: ConfigurableEncoder
    decoder: ConfigurableDecoder

    def _initialize_model(  # noqa: PLR0913
        self,
        input_size: tuple[int, int],
        input_channels: int,
        output_channels: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        embedding_size: int,
        **kwargs: dict,
    ):
        """
        Initialize the autoencoder model. The autoencoder uses the configurable
        encoder and decoder.

        Args:
            input_size (tuple[int, int]): Input size of tensor
            input_channels (int): Number of input channels
            output_channels (int): Number of output channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            embedding_size (int): Size of the embedding / encoding.
        """

        self.input_size = input_size
        self.input_channels = input_channels
        self.output_channels = output_channels

        self.base_channels = base_channels
        self.num_stages = num_stages

        self.blocks_per_stage = blocks_per_stage
        self.embedding_size = embedding_size

        self.encoder = ConfigurableEncoder(
            input_size=self.input_size,
            input_channels=self.input_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

        self.decoder = ConfigurableDecoder(
            output_size=self.input_size,
            image_heights=self.encoder.image_heights,
            image_widths=self.encoder.image_widths,
            output_channels=self.output_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

    def train(  # noqa: PLR0913  # TODO: fix signature
        self,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        tags: dict[str, str],
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        logger=None,
    ):
        """
        Train the encoder weights by SGD method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            tags: Tags to associate with the training run
        """

        params = self.to_params_dict()
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate

        criterion = nn.MSELoss()
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)

        for epoch_idx in range(epochs):
            if logger:
                logger.info(f"Starting epoch {epoch_idx + 1}/{epochs}")

            self.encoder.train()
            self.decoder.train()

            for batch_idx, train_bscans_batched in enumerate(train_dataloader):
                train_bscans_batched = train_bscans_batched.to(self.encoder.device)  # noqa: PLW2901
                bscans_reconstructed = self.decoder(self.encoder(train_bscans_batched))

                loss = criterion(train_bscans_batched, bscans_reconstructed)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            mlflow.log_metric("loss", loss.item(), step=epoch_idx)

            val_loss = self._calculate_loss(data_loader=val_dataloader)
            mlflow.log_metric("val loss", val_loss, step=epoch_idx)

        train_data_example = train_dataloader.dataset[0]
        self.log_model(input_tensor=train_data_example, artifact_path=self.name)

    def _calculate_loss(
        self,
        data_loader: DataLoader,
    ):
        """
        Calculate the loss over a given data loader.

        Args:
            data_loader: DataLoader for the dataset.

        Returns:
            float: The average loss over the dataset.
        """

        self.encoder.eval()
        self.decoder.eval()
        criterion = nn.MSELoss()
        loss = 0.0
        batch_idx = -1
        with torch.no_grad():
            for batch_idx, bscans_batched in enumerate(data_loader):
                bscans_batched = bscans_batched.to(self.encoder.device)  # noqa: PLW2901
                bscans_reconstructed = self.decoder(self.encoder(bscans_batched))
                loss += criterion(bscans_batched, bscans_reconstructed).item()

        loss /= batch_idx + 1
        return loss

    def evaluate(  # TODO: move evaluation out of class? or move to base class?
        self,
        test_dataloader: DataLoader,
    ):
        """
        Train the encoder weights by Adam method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            test_dataloader: DataLoader for the test dataset.
        """

        loss = self._calculate_loss(data_loader=test_dataloader)
        mlflow.log_metric("test loss", loss)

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

        self.encoder.eval()
        embedding_data = self.encoder(bscan_transformed.unsqueeze(0))
        embedding_data = embedding_data.squeeze(0).detach().cpu().numpy()

        return Embedding(
            timestamp=bscan.timestamp, embedding_data=embedding_data, source_file=bscan.source_file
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

        current_scan_data = np.empty((2 * bscan_shape[0], bscan_shape[1], bscan_shape[2]))

        current_scan_data[0::2] = np.real(bscan.scan_data)
        current_scan_data[1::2] = np.imag(bscan.scan_data)

        return BScan(
            timestamp=bscan.timestamp,
            scan_data=current_scan_data,
            ascan_sampling_time=bscan.ascan_sampling_time,
            source_file=bscan.source_file,
            measurement_names=bscan.measurement_names,
        )

    @staticmethod
    def compose_bscans_to_tensor(batch: list[list[BScan]]) -> torch.Tensor:
        """
        Collate a list of channeled BScan data objects into a batched tensor with two Nx2 channels

        Args:
            batch: List of lists of BScan objects to collate.
        Returns:
            Batched tensor of shape (batch_size, 2*measurements, bscan length, ascan length).
        """
        timestamps = [bscan.timestamp for bscan_list in batch for bscan in bscan_list]

        real = np.stack([bscan.scan_data.real for bscan_list in batch for bscan in bscan_list])
        imag = np.stack([bscan.scan_data.imag for bscan_list in batch for bscan in bscan_list])
        combined = np.stack([real, imag], axis=2).reshape(
            real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
        )
        return torch.from_numpy(combined).float(), np.array(timestamps)
