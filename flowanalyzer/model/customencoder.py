"""Encoder for ResNet models."""

import numpy as np
import torch
from torch import nn, optim

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.baseencoder import BaseDecoderModel, BaseEncoderModel


class CustomEncoder(BaseEncoderModel):
    """
    Custom class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def __init__(
        self,
        model_storage: DataStorage,
        model_id: str,
        input_dim: int,
        hidden_dim: int,
        encoding_dim: int,
        **kwargs,
    ):
        """
        Initializes the CustomEncoder model.

        Args:
            model_storage (DataStorage): Storage instance for the model.
            input_dim (int): Dimensions of encoder input.
            hidden_dim (int): Dimensions of hidden layer.
            encoding_dim (int): Dimensions of encoding.
        """

        super().__init__(
            model_storage=model_storage,
            model_id=model_id,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            encoding_dim=encoding_dim,
            **kwargs,
        )

    def _initialize_model(self, **kwargs):
        """
        Initialize the model.
        CustomEncoder uses a fully-connected model with ReLU activation.

        Args:
            input_dim (int): Dimensions of encoder input.
            hidden_dim (int): Dimensions of hidden layer.
            encoding_dim (int): Dimensions of encoding.
        """
        input_dim = kwargs.get("input_dim")
        hidden_dim = kwargs.get("hidden_dim")
        encoding_dim = kwargs.get("encoding_dim")
        self.model = nn.Sequential(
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

        return self.model(x)


class CustomDecoder(BaseDecoderModel):
    """
    Custom class for decoder models.
    Decoders are used to convert data into a format suitable for training models.
    """

    def __init__(
        self,
        model_storage: DataStorage,
        encoding_dim: int,
        hidden_dim: int,
        output_dim: int,
        **kwargs,
    ):
        """
        Initializes the CustomEncoder model.

        Args:
            model_storage (DataStorage): Storage instance for the model.
            encoding_dim (int): Dimensions of encoding.
            hidden_dim (int): Dimensions of hidden layer.
            output_dim (int): Dimensions of decoder output.
        """

        super().__init__(
            model_storage=model_storage,
            encoding_dim=encoding_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            **kwargs,
        )

    def _initialize_model(self, **kwargs):
        """
        Initialize the model.
        CustomDecoder uses a fully-connected model with ReLU activation.

        Args:
            encoding_dim (int): Dimensions of encoding.
            hidden_dim (int): Dimensions of hidden layer.
            output_dim (int): Dimensions of decoder output.
        """
        output_dim = kwargs.get("output_dim")
        hidden_dim = kwargs.get("hidden_dim")
        encoding_dim = kwargs.get("encoding_dim")
        self.model = nn.Sequential(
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

        return self.model(x)


class CustomAutoEncoder(BaseAutoEncoder):
    """Custom AutoEncoder model."""

    input_dim: int
    hidden_dim: int
    encoding_dim: int
    output_dim: int

    def __init__(  # noqa: PLR0913
        self,
        model_id: str,
        model_type: str,
        model_storage: DataStorage,
        input_dim: int,
        hidden_dim: int,
        encoding_dim: int,
        output_dim: int,
    ):
        """
        Initializes the CustomAutoEncoder with a fully-connected model.

        Args:
            model_id: Unique identifier for the model.
            model_type: Type of the model, should be "custom".
            model_storage: Storage instance for the model.
            input_dim: Dimensions of encoder input
            hidden_dim: Dimensions of hidden layer
            encoding_dim: Dimensions of encoding
            output_dim: Dimensions of decoder output
        """

        if model_type.lower() != "custom":
            raise ValueError(
                f"Model type {model_type} is not supported for CustomAutoEncoder. Only for "
                f"'Custom'."
            )

        super().__init__(
            model_id=model_id,
            model_type=model_type,
            model_storage=model_storage,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            encoding_dim=encoding_dim,
            output_dim=output_dim,
        )

    def _initialize_model(self, **kwargs):
        """
        Initialize the model. This method is called in the initialization.
        """
        input_dim = kwargs.get("input_dim")
        output_dim = kwargs.get("output_dim")
        hidden_dim = kwargs.get("hidden_dim")
        encoding_dim = kwargs.get("encoding_dim")

        self.encoder = CustomEncoder(
            model_storage=self.model_storage,
            model_id=self.model_id,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            encoding_dim=encoding_dim,
        )
        self.decoder = CustomDecoder(
            model_storage=self.model_storage,
            model_id=self.model_id,
            encoding_dim=encoding_dim,
            hidden_dim=hidden_dim,
            output_dim=output_dim,
        )

    def train(self, bscans: list[BScan], epochs: int, batch_size: int, learning_rate: float = 1e-3):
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
                    device=self.encoder.device,
                )

                output = self.decoder(self.encoder(input))

                loss = criterion(input, output)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        self.encoder.save_weights()
        self.decoder.save_weights()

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
