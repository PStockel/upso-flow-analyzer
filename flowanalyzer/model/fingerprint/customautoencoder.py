"""Encoder for ResNet models."""

from typing import Optional

import mlflow
import numpy as np
import torch
from torch import nn, optim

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
            model_id=self.model_id,
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            encoding_dim=self.encoding_dim,
            version=self.version,
        )
        self.decoder = CustomDecoder(
            model_id=self.model_id,
            encoding_dim=self.encoding_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.output_dim,
            version=self.version,
        )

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
        Train the encoder weights by Adam method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            mlflow_resource: MLflow client instance
            tags: Tags to associate with the training run
        """

        params = self.to_params_dict(exclude=["normalization", "postprocessing"])
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate

        with self.log_training(mlflow_resource, params, tags):
            self.log_input(bscans, mlflow_resource, name="bscans")

            self.encoder.train()
            self.decoder.train()
            criterion = nn.MSELoss()
            params = list(self.encoder.parameters()) + list(self.decoder.parameters())
            optimizer = optim.Adam(params, lr=learning_rate)

            num_of_batches = int(np.ceil(len(bscans) / batch_size))

            for _ in range(epochs):
                for batch_idx in range(num_of_batches):
                    bscan_batched = bscans[batch_idx * batch_size : (batch_idx + 1) * batch_size]

                    input = torch.tensor(
                        np.array([bscan.scan_data for bscan in bscan_batched]),
                        dtype=torch.float,
                        device=self.encoder.device,
                    )

                    output = self.decoder(self.encoder(input))

                    loss = criterion(input, output)
                    mlflow_resource.log_metric("loss", loss.item(), step=batch_idx)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            self.log_model(
                mlflow_resource=mlflow_resource, input_tensor=input, artifact_path=self.name
            )

    def log_model(
        self,
        mlflow_resource: mlflow,
        input_tensor: Optional[torch.tensor] = None,
        artifact_path: Optional[str] = None,
    ):
        """Logs the model to MLflow.

        Args:
         mlflow_resource (mlflow): MLflow client instance.
         input_tensor (Optional[torch.tensor]): Optional Input tensor to log to provide
            model signature in mlflow.
         artifact_path (Optional[str]): Optional path to the model file within
            the MLflow artifact store.

        """
        super().log_model(
            mlflow_resource=mlflow_resource, input_tensor=input_tensor, artifact_path=artifact_path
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
