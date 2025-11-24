"""Conditional ResNet decoder model"""

import torch
from torch import nn

from flowanalyzer.model.convertermodels.configurabledecoder import ConfigurableDecoder


class ConditionalDecoder(ConfigurableDecoder):
    """Conditional ResNet decoder model that expects the temperature as conditional input"""

    def _initialize_model(
        self, output_size: tuple[int, int], output_channels: int, embedding_size: int, **kwargs
    ):
        """
        Initializes the conditional decoder model.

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
            output_size=output_size,
            output_channels=output_channels,
            embedding_size=embedding_size,
            **kwargs,
        )

        # Add temperature channel to output feature dimensions
        self.model[0] = nn.Linear(self.model[0].in_features + 1, self.model[0].out_features)

    def forward_with_condition(
        self, input_tensor: torch.Tensor, temperature_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Applying the model to the input tensor concatenated with
        temperature_tensor (conditioning).

        Args:
            input_tensor: Input tensor
            temperature_tensor: Temperature tensor (condition)

        Returns:
            Model output tensor
        """

        combined = torch.cat([input_tensor, temperature_tensor.unsqueeze(1)], dim=1)
        return self(combined)
