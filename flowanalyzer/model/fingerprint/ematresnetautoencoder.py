"""Configurable AutoEncoder for ResNet models that are trained on EMAT data."""

import ast

import mlflow
import numpy as np
import torch
from git import Optional
from torch import nn, optim
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.pytorchmodule.baseencoder import BaseDecoderModel, BaseEncoderModel


# Configurable Residual Block
class ResidualBlock(nn.Module):
    """Rosenxt residual block model"""

    def __init__(self, channels: int, activation=nn.ReLU()):
        """Init method of residual block"""
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            activation,
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.activation = activation

    def forward(self, x: torch.tensor) -> torch.tensor:
        """Forward method of residual block"""

        return self.activation(x + self.block(x))


# Encoder
class ConfigurableEncoder(BaseEncoderModel):
    """configurable ResNet encoder model"""

    input_size: tuple[int, int]
    in_channels: int
    base_channels: int
    num_stages: int
    blocks_per_stage: int
    latent_dim: int

    def _initialize_model(self, **kwargs: dict):
        """
        Initialize the encoder model. The Configurable encoder uses sequential
        layers symmetric to the decoder.

        Args:
            input_size (tuple[int, int]): Tuple with input image size
            in_channels (int): Number of input channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            latent_dim (int): Number of dimensions in latent space
            activation (nn.Module): Activation function
        """

        self.input_size = (
            ast.literal_eval(kwargs.get("input_size"))
            if isinstance(kwargs.get("input_size"), str)
            else kwargs.get("input_size")
        )
        self.in_channels = int(kwargs.get("in_channels"))
        self.base_channels = int(kwargs.get("base_channels"))
        self.num_stages = int(kwargs.get("num_stages"))
        self.blocks_per_stage = int(kwargs.get("blocks_per_stage"))
        self.latent_dim = int(kwargs.get("latent_dim"))
        self.activation = nn.ReLU(inplace=True)

        h_in, w_in = self.input_size
        self.h = [h_in]
        self.w = [w_in]

        layers = [
            nn.Conv2d(
                in_channels=self.in_channels,
                out_channels=self.base_channels,
                kernel_size=(7, 7),
                stride=(2, 2),
                padding=(3, 3),
            ),
            nn.BatchNorm2d(self.base_channels),
            self.activation,
        ]

        h, w = self.get_outshape_conv2d(
            input_size=(h_in, w_in), stride=2, kernel_size=7, padding=3, dilitation=1
        )
        self.h.append(h)
        self.w.append(w)

        in_ch = self.base_channels
        for _ in range(self.num_stages):
            out_ch = in_ch * 2
            layers.append(
                nn.Conv2d(in_ch, out_ch, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
            )
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(self.activation)

            h, w = self.get_outshape_conv2d(
                input_size=(self.h[-1], self.w[-1]),
                stride=2,
                kernel_size=3,
                padding=1,
                dilitation=1,
            )

            self.h.append(h)
            self.w.append(w)

            for _ in range(self.blocks_per_stage):
                layers.append(ResidualBlock(out_ch, self.activation))
            in_ch = out_ch

        layers.append(nn.Flatten())
        layers.append(nn.Linear(out_ch * self.h[-1] * self.w[-1], self.latent_dim))

        self.model = nn.Sequential(*layers)

    def get_outshape_conv2d(
        self,
        input_size: int | tuple[int, int] = 64,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 2,
        padding: int | tuple[int, int] = 1,
        dilitation: int | tuple[int, int] = 1,
    ) -> tuple[int, int]:
        """
        Returns the expected output shape of a nn.Conv2d layer.

        Args:
            input_size: Input size of tensor
            kernel_size: Size of kernel
            stride: Stride of kernel
            padding: Padding of input
            dilitation: Dilitation of kernel

        Returns:
            shape (tuple[int,int]): Shape of output tensor
        """

        if type(input_size) is not tuple:
            input_size = (input_size, input_size)

        if type(kernel_size) is not tuple:
            kernel_size = (kernel_size, kernel_size)

        if type(stride) is not tuple:
            stride = (stride, stride)

        if type(padding) is not tuple:
            padding = (padding, padding)

        if type(dilitation) is not tuple:
            dilitation = (dilitation, dilitation)

        h_out = int(
            np.floor(
                (input_size[0] + 2 * padding[0] - dilitation[0] * (kernel_size[0] - 1) - 1)
                / stride[0]
                + 1
            )
        )
        w_out = int(
            np.floor(
                (input_size[1] + 2 * padding[1] - dilitation[1] * (kernel_size[1] - 1) - 1)
                / stride[1]
                + 1
            )
        )

        return (h_out, w_out)

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of encoder
        """

        return self.model(x)


class ConfigurableDecoder(BaseDecoderModel):
    """Configurable ResNet decoder model"""

    h_encoder: list[int]
    w_encoder: list[int]
    out_channels: int
    base_channels: int
    num_stages: int
    blocks_per_stage: int
    latent_dim: int

    def _initialize_model(self, **kwargs: dict):
        """
        Initialize the decoder model. The Configurable decoder uses sequential
        layers symmetric to the encoder.

        Args:
            h_encoder (list[int]): List of encoding heights
            w_encoder (list[int]): List of encoding widths
            out_channels (int): Number of output channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            latent_dim (int): Number of dimensions in latent space
            activation (nn.Module): Activation function
        """

        self.h_encoder = kwargs.get("h_encoder")
        self.w_encoder = kwargs.get("w_encoder")
        self.out_channels = int(kwargs.get("out_channels"))
        self.base_channels = int(kwargs.get("base_channels"))
        self.num_stages = int(kwargs.get("num_stages"))
        self.blocks_per_stage = int(kwargs.get("blocks_per_stage"))
        self.latent_dim = int(kwargs.get("latent_dim"))
        self.activation = nn.ReLU(inplace=True)

        in_ch = self.base_channels * (2**self.num_stages)
        layers = [nn.Linear(self.latent_dim, in_ch * self.h_encoder[-1] * self.w_encoder[-1])]
        layers.append(
            nn.Unflatten(dim=1, unflattened_size=(in_ch, self.h_encoder[-1], self.w_encoder[-1]))
        )

        for stage in range(self.num_stages):
            out_ch = in_ch // 2
            for _ in range(self.blocks_per_stage):
                layers.append(ResidualBlock(in_ch, self.activation))

            h_output_padding, w_output_padding = self.get_output_padding_transconv2d(
                input_size=(self.h_encoder[-(stage + 1)], self.w_encoder[-(stage + 1)]),
                output_size=(self.h_encoder[-(stage + 2)], self.w_encoder[-(stage + 2)]),
                kernel_size=3,
                stride=2,
                padding=1,
            )

            layers.append(
                nn.ConvTranspose2d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=(3, 3),
                    stride=(2, 2),
                    padding=(1, 1),
                    output_padding=(h_output_padding, w_output_padding),
                )
            )

            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(self.activation)
            in_ch = out_ch

        h_output_padding, w_output_padding = self.get_output_padding_transconv2d(
            input_size=(self.h_encoder[1], self.w_encoder[1]),
            output_size=(self.h_encoder[0], self.w_encoder[0]),
            kernel_size=7,
            stride=2,
            padding=3,
        )

        layers.append(
            nn.ConvTranspose2d(
                in_channels=in_ch,
                out_channels=self.out_channels,
                kernel_size=(7, 7),
                stride=(2, 2),
                padding=(3, 3),
                output_padding=(h_output_padding, w_output_padding),
            )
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
        Returns the expected output_padding parameter of a nn.ConvTranspose2d layer.

        Args:
            input_size: Input size of tensor
            output_size: Output size of tensor
            kernel_size: Size of kernel
            stride: Stride of kernel
            padding: Padding of input
            dilitation: Dilitation of kernel

        Returns:
            output_padding (tuple[int,int]): output_padding parameter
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
            output_size[0] - ((input_size[0] - 1) * stride[0] - 2 * padding[0] + kernel_size[0])
        )
        w_output_padding = int(
            output_size[1] - ((input_size[1] - 1) * stride[1] - 2 * padding[1] + kernel_size[1])
        )

        return (h_output_padding, w_output_padding)

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of decoder
        """

        return self.model(x)


class EmatResNetAutoEncoder(BaseAutoEncoder):
    """Configurable ResNet AutoEncoder model for EMAT data."""

    input_size: list[int]
    in_channels: int
    base_channels: int
    num_stages: int
    blocks_per_stage: int
    latent_dim: int

    encoder_cls = ConfigurableEncoder
    decoder_cls = ConfigurableDecoder
    encoder: ConfigurableEncoder
    decoder: ConfigurableDecoder

    def _initialize_model(self, **kwargs: dict):
        """
        Initialize the autoencoder model. The autoencoder uses the configurable
        encoder and decoder.

        Args:
            input_size (tuple[int, int]): Input size of tensor
            in_channels (int): Number of input channels
            out_channels (int): Number of output channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            latent_dim (int): Number of dimensions in latent space
        """

        self.input_size = kwargs.get("input_size")
        self.in_channels = int(kwargs.get("in_channels"))
        self.out_channels = int(kwargs.get("out_channels"))

        self.base_channels = int(kwargs.get("base_channels"))
        self.num_stages = int(kwargs.get("num_stages"))

        self.blocks_per_stage = int(kwargs.get("blocks_per_stage"))
        self.latent_dim = int(kwargs.get("latent_dim"))

        self.encoder = ConfigurableEncoder(
            input_size=self.input_size,
            in_channels=self.in_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            latent_dim=self.latent_dim,
        )

        self.decoder = ConfigurableDecoder(
            h_encoder=self.encoder.h,
            w_encoder=self.encoder.w,
            out_channels=self.out_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            latent_dim=self.latent_dim,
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
        Train the encoder weights by SGD method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            bscans: List of BScan objects to encode.
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            mlflow_resource: MLflow client instance
            tags: Tags to associate with the training run
        """

        params = self.to_params_dict()
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate

        criterion = nn.MSELoss()
        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=1e-4)

        for epoch_idx in range(epochs):
            if logger:
                logger.info(f"Starting epoch {epoch_idx + 1}/{epochs}")

            self.encoder.train()
            self.decoder.train()

            for batch_idx, (bscans_batched, _) in enumerate(train_dataloader):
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
            for batch_idx, (bscans_batched, _) in enumerate(val_dataloader):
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
        with torch.no_grad():
            loss = 0.0
            for batch_idx, (bscans_batched, _) in enumerate(test_dataloader):
                bscans_batched = bscans_batched.to(self.encoder.device)  # noqa: PLW2901
                bscans_reconstructed = self.decoder(self.encoder(bscans_batched))
                loss += criterion(bscans_batched, bscans_reconstructed).item()

        loss /= batch_idx + 1
        mlflow.log_metric("test loss", loss)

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

        self.encoder.eval()
        embedding_data = self.encoder(bscan_transformed.unsqueeze(0))
        embedding_data = embedding_data.squeeze(0).detach().cpu().numpy()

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

        bscan_shape = bscan.scan_data.shape

        current_scan_data = np.empty((2 * bscan_shape[0], bscan_shape[1], bscan_shape[2]))

        current_scan_data[0::2] = np.real(bscan.scan_data)
        current_scan_data[1::2] = np.imag(bscan.scan_data)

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
        Collate a list of channeled BScan data objects into a batched tensor with two Nx2 channels

        Args:
            batch: List of lists of BScan objects to collate.
        Returns:
            Batched tensor of shape (batch_size, 2*measurements, bscan length, ascan length).
        """
        timestamps = [bscan.timestamp for bscan_list in batch for bscan in bscan_list]

        real = np.stack([bscan.scan_data.real for bscan_list in batch for bscan in bscan_list])
        imag = np.stack([bscan.scan_data.imag for bscan_list in batch for bscan in bscan_list])
        combined = np.stack([real, imag], axis=2).reshape(
            real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
        )
        return torch.from_numpy(combined).float(), np.array(timestamps)
