"""Example for a custom encoder and decoder class as PyTorch modules."""

import torch
from torch import nn

from flowanalyzer.model.pytorchmodule.baseencoder import BaseDecoderModel, BaseEncoderModel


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
