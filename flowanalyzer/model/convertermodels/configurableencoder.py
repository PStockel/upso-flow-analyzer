"""Configurable ResNet encoder model"""

import numpy as np
import torch
from torch import nn

from flowanalyzer.model.convertermodels.encoder import BaseEncoderModel
from flowanalyzer.utils.modelutils import get_activation_fn


class ConfigurableEncoder(BaseEncoderModel):
    """Configurable ResNet encoder model using ReLU activation function
    with adjustable number of stages and blocks per stage.

    Attributes:
        base_channels (int): Number of base channels after first conv layer.
        num_stages (int): Number of downsampling stages.
        blocks_per_stage (int): Number of residual blocks per stage.
        activation_method (str): Activation function to use throughout the model.
    """

    base_channels: int
    num_stages: int
    blocks_per_stage: int
    activation_method: str

    def __init__(  # noqa: PLR0913
        self,
        input_size: tuple[int, int],
        input_channels: int,
        embedding_size: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        **kwargs,
    ):
        """
        Initializes the configurable encoder model.

        Args:
            name (str): Name of the model.
            run_id (str): Unique identifier of the MLFlow run the model was trained in.
            version (int): Version of the model defaults to 0 for a newly initialized model
            **kwargs: Additional parameters for the encoder model.
        """
        super().__init__(
            name=name,
            run_id=run_id,
            version=version,
            input_size=input_size,
            input_channels=input_channels,
            embedding_size=embedding_size,
            base_channels=base_channels,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            **kwargs,
        )

    def _initialize_model(
        self, input_size: tuple[int, int], input_channels: int, embedding_size: int, **kwargs
    ):
        """
        Initialize the encoder model. The Configurable encoder uses sequential
        layers symmetric to the decoder.

        Args:
            input_size (tuple[int, int]): Tuple with input image size
            input_channels (int): Number of input channels, e.g., real and imaginary part (2).
            embedding_size (int): Size of the embedding / encoding.
            base_channels (int): Number of base channels (= number of channels after first conv
                layer)
            num_stages (int): Number of downsampling stages
            blocks_per_stage (int): Number of residual blocks per stage

        Raises:
            ValueError: If num_stages is less than 1
        """

        self.input_size = input_size
        self.input_channels = input_channels
        self.embedding_size = embedding_size
        self.base_channels: int = kwargs.get("base_channels")
        self.num_stages: int = kwargs.get("num_stages")
        self.blocks_per_stage: int = kwargs.get("blocks_per_stage")
        self.activation_method: str = kwargs.get("activation_method", "relu")

        input_height, input_width = self.input_size
        self.image_heights = [input_height]
        self.image_widths = [input_width]

        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels=self.input_channels,
                out_channels=self.base_channels,
                kernel_size=(7, 7),
                stride=(2, 2),
                padding=(3, 3),
            ),
            nn.BatchNorm2d(self.base_channels),
            get_activation_fn(self.activation_method, inplace=True),
        ]

        height, width = self.get_outshape_conv2d(
            input_size=(input_height, input_width),
            stride=2,
            kernel_size=7,
            padding=3,
            dilatation=1,
        )
        self.image_heights.append(height)
        self.image_widths.append(width)

        stage_input_channels = self.base_channels
        if self.num_stages < 1:
            raise ValueError("Number of stages for Encoder must be at least 1")
        stage_output_channels = 0
        for _ in range(self.num_stages):
            stage_output_channels = stage_input_channels * 2
            layers.append(
                nn.Conv2d(
                    stage_input_channels,
                    stage_output_channels,
                    kernel_size=(3, 3),
                    stride=(2, 2),
                    padding=(1, 1),
                ),
            )
            layers.append(nn.BatchNorm2d(stage_output_channels))
            layers.append(get_activation_fn(self.activation_method, inplace=True))

            height, width = self.get_outshape_conv2d(
                input_size=(self.image_heights[-1], self.image_widths[-1]),
                stride=2,
                kernel_size=3,
                padding=1,
                dilatation=1,
            )

            self.image_heights.append(height)
            self.image_widths.append(width)

            for _ in range(self.blocks_per_stage):
                layers.append(ResidualBlock(stage_output_channels, self.activation_method))
            stage_input_channels = stage_output_channels

        layers.append(nn.Flatten())
        layers.append(
            nn.Linear(
                stage_output_channels * self.image_heights[-1] * self.image_widths[-1],
                self.embedding_size,
            )
        )

        self.model = nn.Sequential(*layers)

    @staticmethod
    def get_outshape_conv2d(
        input_size: int | tuple[int, int] = 64,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 2,
        padding: int | tuple[int, int] = 1,
        dilatation: int | tuple[int, int] = 1,
    ) -> tuple[int, int]:
        """
        Returns the expected output shape of a nn.Conv2d layer.

        Args:
            input_size: Input size of tensor
            kernel_size: Size of kernel
            stride: Stride of kernel
            padding: Padding of input
            dilatation: Dilatation of kernel

        Returns:
            shape (tuple[int, int]): Shape of output tensor
        """

        if type(input_size) is not tuple:
            input_size = (input_size, input_size)

        if type(kernel_size) is not tuple:
            kernel_size = (kernel_size, kernel_size)

        if type(stride) is not tuple:
            stride = (stride, stride)

        if type(padding) is not tuple:
            padding = (padding, padding)

        if type(dilatation) is not tuple:
            dilatation = (dilatation, dilatation)

        h_out = int(
            np.floor(
                (input_size[0] + 2 * padding[0] - dilatation[0] * (kernel_size[0] - 1) - 1)
                / stride[0]
                + 1,
            ),
        )
        w_out = int(
            np.floor(
                (input_size[1] + 2 * padding[1] - dilatation[1] * (kernel_size[1] - 1) - 1)
                / stride[1]
                + 1,
            ),
        )

        return h_out, w_out


class ResidualBlock(nn.Module):
    """
    Residual block model for Encoder and Decoder models.
    Consists of two convolutional layers with batch normalization and ReLU activation.
    The input is added to the output before the final activation function.
    """

    def __init__(self, channels: int, activation_method="relu"):
        """Init method of residual block"""
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            get_activation_fn(activation_method, inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.activation = get_activation_fn(activation_method, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward method of residual block"""

        return self.activation(x + self.block(x))
