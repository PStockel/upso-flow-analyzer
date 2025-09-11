"""Encoder for ResNet models."""

import mlflow
import numpy as np
import torch
from torch import nn, optim

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.baseencoder import BaseDecoderModel, BaseEncoderModel


class CustomEncoder(BaseEncoderModel):
    """
    Custom class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    input_dim: int
    hidden_dim: int
    encoding_dim: int

    def _initialize_model(self, **kwargs):
        """
        Initialize the model.
        CustomEncoder uses a fully-connected model with ReLU activation.

        Args:
            input_dim (int): Dimensions of encoder input.
            hidden_dim (int): Dimensions of hidden layer.
            encoding_dim (int): Dimensions of encoding.
        """
        self.input_dim = int(kwargs.get("input_dim"))
        self.hidden_dim = int(kwargs.get("hidden_dim"))
        self.encoding_dim = int(kwargs.get("encoding_dim"))
        self.model = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.encoding_dim),
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        return self.model(x)


class CustomDecoder(BaseDecoderModel):
    """
    Custom class for decoder models.
    Decoders are used to convert data into a format suitable for training models.
    """

    encoding_dim: int
    hidden_dim: int
    output_dim: int

    def _initialize_model(self, **kwargs):
        """
        Initialize the model.
        CustomDecoder uses a fully-connected model with ReLU activation.

        Args:
            encoding_dim (int): Dimensions of encoding.
            hidden_dim (int): Dimensions of hidden layer.
            output_dim (int): Dimensions of decoder output.
        """
        self.output_dim = int(kwargs.get("output_dim"))
        self.hidden_dim = int(kwargs.get("hidden_dim"))
        self.encoding_dim = int(kwargs.get("encoding_dim"))
        self.model = nn.Sequential(
            nn.Linear(self.encoding_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.output_dim),
            nn.Tanh(),
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        return self.model(x)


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

        params = self._to_params_dict()
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate

        with self.log_training(mlflow_resource, params, tags):
            self.log_input_bscans(bscans, mlflow_resource, name="bscans")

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

            self.log_model(mlflow_resource=mlflow_resource, input=input, artifact_path=self.name)

    def log_model(self, mlflow_resource, input, artifact_path):
        """Logs the model to MLflow."""
        super().log_model(mlflow_resource=mlflow_resource, input=input, artifact_path=artifact_path)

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
