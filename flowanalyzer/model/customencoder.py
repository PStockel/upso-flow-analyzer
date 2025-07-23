"""Encoder for ResNet models."""

import numpy as np
import torch
from torch import nn, optim

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.model.baseencoder import BaseAutoEncoder, BaseDecoder, BaseEncoder


class CustomEncoder(BaseEncoder):
    """
    Custom class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        encoding_dim: int,
    ):
        """
        Initializes the CustomEncoder model.
        """

        super().__init__()
        self.encoder_model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, encoding_dim),
        )

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        return self.encoder_model(x)


class CustomDecoder(BaseDecoder):
    """
    Custom class for decoder models.
    Decoders are used to convert data into a format suitable for training models.
    """

    def __init__(
        self,
        encoding_dim: int,
        hidden_dim: int,
        output_dim: int,
    ):
        """
        Initializes the CustomDecoder model.
        """
        super().__init__()
        self.decoder_model = nn.Sequential(
            nn.Linear(encoding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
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

        return self.decoder_model(x)


class CustomAutoEncoder(BaseAutoEncoder):
    """Custom AutoEncoder model."""

    input_dim: int
    hidden_dim: int
    encoding_dim: int
    output_dim: int

    def __init__(  # noqa: PLR0913
        self,
        input_dim: int,
        hidden_dim: int,
        encoding_dim: int,
        output_dim: int,
        id: str = "na",
        model_type: str = "custom",
    ):
        """
        Initializes the CustomAutoEncoder with a fully-connected model.

        Args:
            input_dim: Dimensions of encoder input
            hidden_dim: Dimensions of hidden layer
            encoding_dim: Dimensions of encoding
            output_dim: Dimensions of decoder output
            id: Unique identifier for the model.
            model_type: Type of the model, should be "custom".

        """

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        self.output_dim = output_dim

        super().__init__(id=id, model_type=model_type)

    def _initialize_model(self):
        """
        Initialize the model. This method is called in the initialization.
        """

        self.encoder = CustomEncoder(self.input_dim, self.hidden_dim, self.encoding_dim)
        self.decoder = CustomDecoder(self.encoding_dim, self.hidden_dim, self.output_dim)

        self.encoder.to(self.device)
        self.decoder.to(self.device)

    def train_encoder(
        self, bscans: list[BScan], epochs: int, batch_size: int, learning_rate: float = 1e-3
    ):
        """
        Train the encoder weights by Adam method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
        """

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
                    device=self.device,
                )

                output = self.decoder(self.encoder(input))

                loss = criterion(input, output)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self._save_encoder_weights()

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
            bscan_size = bscan.scan_data.size

            current_scan_data = np.empty(2 * bscan_size)

            current_scan_data[:bscan_size] = np.real(bscan.scan_data).flatten()
            current_scan_data[bscan_size:] = np.imag(bscan.scan_data).flatten()

            bscan_channeled = BScan(
                timestamp=bscan.timestamp,
                scan_data=current_scan_data,
                ascan_sampling_time=bscan.ascan_sampling_time,
                scr_file=bscan.scr_file,
                measurement_names=bscan.measurement_names,
            )

            bscans_channeled.append(bscan_channeled)

        return bscans_channeled
