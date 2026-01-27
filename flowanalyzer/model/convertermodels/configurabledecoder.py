"""Configurable ResNet decoder model"""

from torch import nn

from flowanalyzer.model.convertermodels.configurableencoder import ResidualBlock
from flowanalyzer.model.convertermodels.decoder import BaseDecoderModel
from flowanalyzer.utils.modelutils import get_activation_fn


class ConfigurableDecoder(BaseDecoderModel):
    """Configurable ResNet decoder model"""

    base_channels: int
    num_stages: int
    blocks_per_stage: int
    activation_method: str
    image_heights: list[int]
    image_widths: list[int]

    def __init__(  # noqa: PLR0913
        self,
        output_size: tuple[int, int],
        output_channels: int,
        embedding_size: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        image_heights: list[int],
        image_widths: list[int],
        name: str | None = None,
        run_id: str | None = None,
        version: int = 0,
        **kwargs,
    ):
        """
        Initializes the configurable decoder model.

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
            output_size=output_size,
            output_channels=output_channels,
            embedding_size=embedding_size,
            base_channels=base_channels,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            image_heights=image_heights,
            image_widths=image_widths,
            **kwargs,
        )

    def _initialize_model(
        self, output_size: tuple[int, int], output_channels: int, embedding_size: int, **kwargs
    ):
        """
        Initialize the decoder model. The Configurable decoder uses sequential
        layers symmetric to the encoder.

        Args:
            output_size (tuple[int, int]): SIze of decoder output, e.g., 128,103
            output_channels (int): Number of output channels, e.g., real and imaginary part (2).
            embedding_size (int): Size of the embedding / encoding.
            image_heights (list[int]): List of image heights from encoder at different stages
            image_widths (list[int]): List of image widths from encoder at different stages
            base_channels (int): Number of base channels (= number of channels after first conv
                layer)
            num_stages (int): Number of upsampling stages
            blocks_per_stage (int): Number of residual blocks per stage
            activation (nn.Module): Activation function
        """

        self.output_size = output_size
        self.output_channels = output_channels
        self.embedding_size = embedding_size
        self.blocks_per_stage = int(kwargs.get("blocks_per_stage"))
        self.activation_method = kwargs.get("activation_method", "relu")
        self.image_heights = kwargs.get("image_heights")
        self.image_widths = kwargs.get("image_widths")
        self.base_channels = int(kwargs.get("base_channels"))
        self.num_stages = int(kwargs.get("num_stages"))

        stage_input_channels = self.base_channels * (2**self.num_stages)
        layers: list[nn.Module] = [
            nn.Linear(
                self.embedding_size,
                stage_input_channels * self.image_heights[-1] * self.image_widths[-1],
            )
        ]
        layers.append(
            nn.Unflatten(
                dim=1,
                unflattened_size=(
                    stage_input_channels,
                    self.image_heights[-1],
                    self.image_widths[-1],
                ),
            ),
        )

        if self.num_stages < 1:
            raise ValueError("Number of stages for Decoder must be at least 1")
        for stage in range(self.num_stages):
            stage_output_channels = stage_input_channels // 2
            for _ in range(self.blocks_per_stage):
                layers.append(ResidualBlock(stage_input_channels, self.activation_method))

            output_height_padding, output_width_padding = self.get_output_padding_transconv2d(
                input_size=(self.image_heights[-(stage + 1)], self.image_widths[-(stage + 1)]),
                output_size=(self.image_heights[-(stage + 2)], self.image_widths[-(stage + 2)]),
                kernel_size=3,
                stride=2,
                padding=1,
            )

            layers.append(
                nn.ConvTranspose2d(
                    in_channels=stage_input_channels,
                    out_channels=stage_output_channels,
                    kernel_size=(3, 3),
                    stride=(2, 2),
                    padding=(1, 1),
                    output_padding=(output_height_padding, output_width_padding),
                ),
            )

            layers.append(nn.BatchNorm2d(stage_output_channels))
            layers.append(get_activation_fn(self.activation_method, inplace=True))
            stage_input_channels = stage_output_channels

        output_height_padding, output_width_padding = self.get_output_padding_transconv2d(
            input_size=(self.image_heights[1], self.image_widths[1]),
            output_size=(self.image_heights[0], self.image_widths[0]),
            kernel_size=7,
            stride=2,
            padding=3,
        )

        layers.append(
            nn.ConvTranspose2d(
                in_channels=stage_input_channels,
                out_channels=self.output_channels,
                kernel_size=(7, 7),
                stride=(2, 2),
                padding=(3, 3),
                output_padding=(output_height_padding, output_width_padding),
            ),
        )

        self.model = nn.Sequential(*layers)

    def get_output_padding_transconv2d(
        self,
        input_size: int | tuple[int, int] = 32,
        output_size: int | tuple[int, int] = 64,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 2,
        padding: int | tuple[int, int] = 1,
    ) -> tuple[int, int]:
        """
        Returns the expected output_padding heigth and width of a nn.ConvTranspose2d layer.

        Args:
            input_size: Input size of tensor
            output_size: Output size of tensor
            kernel_size: Size of kernel
            stride: Stride of kernel
            padding: Padding of input

        Returns:
            output_padding (tuple[int, int]): Output padding for height and width
        """

        if type(input_size) is not tuple:
            input_size = (input_size, input_size)

        if type(output_size) is not tuple:
            output_size = (output_size, output_size)

        if type(kernel_size) is not tuple:
            kernel_size = (kernel_size, kernel_size)

        if type(stride) is not tuple:
            stride = (stride, stride)

        if type(padding) is not tuple:
            padding = (padding, padding)

        h_output_padding = int(
            output_size[0] - ((input_size[0] - 1) * stride[0] - 2 * padding[0] + kernel_size[0]),
        )
        w_output_padding = int(
            output_size[1] - ((input_size[1] - 1) * stride[1] - 2 * padding[1] + kernel_size[1]),
        )

        return h_output_padding, w_output_padding
