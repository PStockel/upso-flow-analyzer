"""Configurable variational ResNet encoder model"""

import torch
from torch import nn

from flowanalyzer.model.convertermodels.configurableencoder import ConfigurableEncoder


class ConfigurableVariationalEncoder(ConfigurableEncoder):
    """Configurable variational encoder model using ReLU activation function"""

    def _initialize_model(  # noqa: PLR0913
        self,
        input_size: tuple[int, int],
        input_channels: int,
        embedding_size: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        **kwargs,
    ):
        """
        Initializes the configurable encoder model.

        Args:
            input_size (tuple[int, int]): Input size of tensor
            input_channels (int): Number of input channels
            embedding_size (int): Size of the embedding / encoding.
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            **kwargs: Additional parameters for the encoder model.
        """

        super()._initialize_model(
            input_size=input_size,
            input_channels=input_channels,
            embedding_size=embedding_size,
            base_channels=base_channels,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            **kwargs,
        )
        # Double output feature dimensions by factor of 2 for mu and log_var
        self.model[-1] = nn.Linear(self.model[-1].in_features, 2 * self.model[-1].out_features)

    def forward(self, input_tensor: torch.tensor) -> torch.tensor:
        """
        Applying the model to the input tensor.

        Args:
            input_tensor: Input tensor

        Returns:
            Model output tensor
        """

        mu, _ = self.forward_with_log_var(input_tensor)

        return mu

    def forward_with_log_var(self, input_tensor: torch.tensor) -> tuple[torch.tensor]:
        """
        Applying the model to the input tensor.

        Args:
            input_tensor: Input tensor

        Returns:
            Model output tensor and logarithmic variance
        """

        x = self.model(input_tensor)
        mu, log_var = torch.chunk(x, chunks=2, dim=1)

        return mu, log_var
