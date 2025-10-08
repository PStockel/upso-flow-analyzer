"""Encoder for ResNet models."""

from typing import Optional

import mlflow
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.pytorchmodule.customencoder import CustomDecoder, CustomEncoder


class CustomAutoEncoder(BaseAutoEncoder):
    """Custom AutoEncoder model."""

    input_dim: int
    hidden_dim: int
    encoding_dim: int
    output_dim: int

    encoder_cls = CustomEncoder
    decoder_cls = CustomDecoder
    encoder: CustomEncoder
    decoder: CustomDecoder

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization of the super class.
        """
        self.input_dim = int(kwargs.get("input_dim"))
        self.output_dim = int(kwargs.get("output_dim"))
        self.hidden_dim = int(kwargs.get("hidden_dim"))
        self.encoding_dim = int(kwargs.get("encoding_dim"))

        self.encoder = CustomEncoder(
            run_id=self.run_id,
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            encoding_dim=self.encoding_dim,
            version=self.version,
        )
        self.decoder = CustomDecoder(
            run_id=self.run_id,
            encoding_dim=self.encoding_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            version=self.version,
        )

    def train(  # noqa: PLR0913
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        tags: dict[str, str],
        logger=None,
    ):
        """
        Train the encoder weights by Adam method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            train_dataloader: DataLoader for the training dataset.
            val_dataloader: DataLoader for the validation dataset.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            tags: Tags to associate with the training run
            logger: Optional logger for logging training progress.
        """

        params = self.to_params_dict(exclude=["normalization", "postprocessing"])
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate

        criterion = nn.MSELoss()
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.Adam(params, lr=learning_rate)

        for epoch_idx in range(epochs):
            if logger:
                logger.info(f"Starting epoch {epoch_idx + 1}/{epochs}")
            self.encoder.train()
            self.decoder.train()
            for batch_idx, bscans_batched in enumerate(train_dataloader):
                bscans_batched = bscans_batched.to(self.encoder.device)  # noqa: PLW2901
                bscans_reconstructed = self.decoder(self.encoder(bscans_batched))

                loss = criterion(bscans_batched, bscans_reconstructed)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            mlflow.log_metric("loss", loss.item(), step=epoch_idx)

            self.encoder.eval()
            self.decoder.eval()
            loss = 0.0
            for batch_idx, bscans_batched in enumerate(val_dataloader):
                bscans_batched = bscans_batched.to(self.encoder.device)  # noqa: PLW2901
                bscans_reconstructed = self.decoder(self.encoder(bscans_batched))
                loss += criterion(bscans_batched, bscans_reconstructed)
            loss /= batch_idx + 1
            mlflow.log_metric("val loss", loss.item(), step=epoch_idx)

        self.log_model(input_tensor=bscans_batched, artifact_path=self.name)

    def evaluate(
        self,
        test_dataloader: DataLoader,
    ):
        """
        Train the encoder weights by Adam method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            test_dataloader: DataLoader for the test dataset.
        """

        self.encoder.eval()
        self.decoder.eval()
        criterion = nn.MSELoss()

        loss = 0.0
        for batch_idx, bscans_batched in enumerate(test_dataloader):
            bscans_batched = bscans_batched.to(self.encoder.device)  # noqa: PLW2901
            bscans_reconstructed = self.decoder(self.encoder(bscans_batched))
            loss += criterion(bscans_batched, bscans_reconstructed)

        loss /= batch_idx + 1
        mlflow.log_metric("test loss", loss.item())

    def log_model(
        self,
        input_tensor: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
            input_tensor (Optional[torch.tensor]): Optional Input tensor to log to provide
                model signature in mlflow.
            artifact_path (Optional[str]): Optional path to the model file within
                the MLflow artifact store.

        """
        super().log_model(input_tensor=input_tensor, artifact_path=artifact_path)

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

        embedding_data = self.encoder(bscan_transformed)
        embedding_data = embedding_data.squeeze(-1).squeeze(-1).detach().cpu().numpy()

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
        bscan_size = bscan.scan_data.size

        current_scan_data = np.empty(2 * bscan_size)

        current_scan_data[:bscan_size] = np.real(bscan.scan_data).flatten()
        current_scan_data[bscan_size:] = np.imag(bscan.scan_data).flatten()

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
        Collate a list of BScan data objects into a batched tensor with two channels (real, imag).

        Args:
            batch: List of lists of BScan objects to collate.
        Returns:
            Batched tensor of shape (batch_size * measurements, 2, bscan length, ascan length).
        """
        real = torch.from_numpy(
            np.stack([bscan.scan_data.real for bscan_list in batch for bscan in bscan_list])
        ).float()
        real = real.view(real.shape[0] * real.shape[1], 1, real.shape[2], real.shape[3])
        imag = torch.from_numpy(
            np.stack([bscan.scan_data.imag for bscan_list in batch for bscan in bscan_list])
        ).float()
        imag = imag.view(imag.shape[0] * imag.shape[1], 1, imag.shape[2], imag.shape[3])
        return torch.stack([real, imag], dim=1)
