"""Conditional AutoEncoder for ResNet models that are trained on EMAT data."""

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.convertermodels.conditionaldecoder import ConditionalDecoder
from flowanalyzer.model.convertermodels.configurableencoder import ConfigurableEncoder
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.utils.arrayutils import compose_bscans_to_tensor


class ConditionalEmatResNetAutoEncoder(BaseAutoEncoder):
    """Conditional ResNet AutoEncoder model for EMAT data."""

    input_size: tuple[int, int]
    input_channels: int
    base_channels: int
    num_stages: int
    blocks_per_stage: int
    embedding_size: int
    reconstruction_loss: float
    orthogonality_loss: float
    momentum: float
    weight_decay: float

    criterion: nn.Module
    encoder_cls = ConfigurableEncoder
    decoder_cls = ConditionalDecoder
    encoder: ConfigurableEncoder
    decoder: ConditionalDecoder

    def _initialize_model(  # noqa: PLR0913
        self,
        input_size: tuple[int, int],
        input_channels: int,
        output_channels: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        embedding_size: int,
        reconstruction_loss_scaling: float,
        orthogonality_loss_scaling: float,
        momentum: float,
        weight_decay: float,
        **kwargs: dict,
    ):
        """
        Initialize the autoencoder model. The autoencoder uses the configurable
        encoder and the conditional decoder.

        Args:
            input_size (tuple[int, int]): Input size of tensor
            input_channels (int): Number of input channels
            output_channels (int): Number of output channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            embedding_size (int): Size of the embedding / encoding.
            reconstruction_loss_scaling (float): Scaling of reconstruction loss
            orthogonality_loss_scaling (float): Scaling of orthogonality loss in
                embedding space.
            momentum (float): Momentum parameter of optimizer
            weight_decay (float): Weight decay parameter of optimizer

        """

        self.input_size = input_size
        self.input_channels = input_channels
        self.output_channels = output_channels

        self.base_channels = base_channels
        self.num_stages = num_stages

        self.blocks_per_stage = blocks_per_stage
        self.embedding_size = embedding_size

        self.reconstruction_loss_scaling = reconstruction_loss_scaling
        self.orthogonality_loss_scaling = orthogonality_loss_scaling

        self.momentum = momentum
        self.weight_decay = weight_decay

        self.criterion = nn.MSELoss()

        self.encoder = ConfigurableEncoder(
            input_size=self.input_size,
            input_channels=self.input_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

        self.decoder = ConditionalDecoder(
            output_size=self.input_size,
            image_heights=self.encoder.image_heights,
            image_widths=self.encoder.image_widths,
            output_channels=self.output_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

    def forward_with_embedding(
        self,
        input_tensor: torch.Tensor,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Applying the model to the input tensor and return the model
        output and embedding as tuple.

        Args:
            input_tensor: Input tensor
            **kwargs: Additional input dictionary with
                temperature_tensor (condition) as entry

        Returns:
            Model output tensor and embeddings
        """
        temperature_tensor = kwargs["temperature_tensor"]
        embeddings = self.encoder(input_tensor)
        output_tensor = self.decoder.forward_with_condition(
            input_tensor=embeddings, temperature_tensor=temperature_tensor
        )
        return output_tensor, embeddings

    def forward(
        self,
        input_tensor: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """
        Applying the model to the input tensor.

        Args:
            input_tensor: Input tensor
            **kwargs: Additional input dictionary with
                temperature_tensor (condition) as entry

        Returns:
            Model output tensor and embeddings
        """

        output_tensor, _ = self.forward_with_embedding(
            input_tensor=input_tensor,
            **kwargs,
        )
        return output_tensor

    def train(  # noqa: PLR0913  # TODO: fix signature
        self,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        logger=None,
    ):
        """
        Train the encoder weights by SGD method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            tags: Tags to associate with the training run
            train_dataloader: Dataloader of training data
            val_dataloader: Dataloader of validation data
            logger: Datalogger
        """

        params = self.to_params_dict()
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate
        params["reconstruction_loss_scaling"] = self.reconstruction_loss_scaling
        params["orthogonality_loss_scaling"] = self.orthogonality_loss_scaling
        params["momentum"] = self.momentum
        params["weight_decay"] = self.weight_decay

        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.SGD(
            params, lr=learning_rate, momentum=self.momentum, weight_decay=self.weight_decay
        )

        for epoch_idx in range(epochs):
            if logger:
                logger.info(f"Starting epoch {epoch_idx + 1}/{epochs}")

            self.encoder.train()
            self.decoder.train()

            running_loss = 0.0
            running_reconstruction_loss = 0.0
            running_orthogonality_loss = 0.0
            input_samples = 0

            for _, batch in enumerate(train_dataloader):
                n_samples = batch["input_tensor"].shape[0]
                loss, reconstruction_loss, orthogonality_loss = self._get_batch_loss(
                    batch=batch,
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * n_samples
                running_reconstruction_loss += reconstruction_loss.item() * n_samples
                running_orthogonality_loss += orthogonality_loss.item() * n_samples
                input_samples += n_samples

            loss_dict_train = {
                "Total Loss": running_loss / input_samples,
                "Reconstruction Loss": running_reconstruction_loss / input_samples,
                "Orthogonality Loss": running_orthogonality_loss / input_samples,
            }
            loss_dict_val = self._calculate_loss_dict(dataloader=val_dataloader)

            self.log_metric_to_mlflow(
                metric_dict=loss_dict_train,
                evaluation_type="Training",
                logger=logger,
                step=epoch_idx,
            )
            self.log_metric_to_mlflow(
                metric_dict=loss_dict_val,
                evaluation_type="Validation",
                logger=logger,
                step=epoch_idx,
            )

        train_example = next(iter(train_dataloader))
        input_tensor_example = train_example["input_tensor"].to(self.encoder.device)
        temperature_tensor = train_example["temperature_tensor"].to(self.encoder.device)

        self.log_model(
            input_tensor=input_tensor_example,
            temperature_tensor=temperature_tensor,
            artifact_path=self.name,
        )

    def _calculate_loss_dict(
        self,
        dataloader: DataLoader,
    ) -> dict[str, float]:
        """
        Calculate the loss_dict over a given data loader.

        Args:
            dataloader: DataLoader for the dataset.

        Returns:
            dict[str, float]: A dictionary containing the losses
                over the dataset.
        """

        self.encoder.eval()
        self.decoder.eval()

        running_loss = 0.0
        running_reconstruction_loss = 0.0
        running_orthogonality_loss = 0.0
        input_samples = 0

        with torch.no_grad():
            for _, batch in enumerate(dataloader):
                n_samples = batch["input_tensor"].shape[0]
                loss, reconstruction_loss, orthogonality_loss = self._get_batch_loss(
                    batch=batch,
                )

                running_loss += loss.item() * n_samples
                running_reconstruction_loss += reconstruction_loss.item() * n_samples
                running_orthogonality_loss += orthogonality_loss.item() * n_samples
                input_samples += n_samples

        loss_dict = {
            "Total Loss": running_loss / input_samples,
            "Reconstruction Loss": running_reconstruction_loss / input_samples,
            "Orthogonality Loss": running_orthogonality_loss / input_samples,
        }
        return loss_dict

    def get_input_bscan_tensor(self, bscan: BScan) -> torch.Tensor:
        """
        Transforms a BScan into a tensor suitable for being input to the model.
        Args:
            bscan: BScan object to transform.
        Returns:
            torch.Tensor: BScan tensor ready for input to the model.
        """

        bscan_transformed = torch.tensor(
            bscan.scan_data, dtype=torch.float, device=self.encoder.device
        )

        return bscan_transformed.unsqueeze(0)

    def get_bscan_embedding(self, bscan: BScan) -> Embedding:
        """
        Creates a single embedding for a BScan using the encoder model.

        Args:
            bscan: BScan object to encode.

        Returns:
            Embedding: A single embedding for a BScan using the encoder model.
        """
        bscan_transformed = self.get_input_bscan_tensor(bscan=bscan)

        self.encoder.eval()
        embedding_data = self.encoder(bscan_transformed)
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
            temperature=bscan.temperature,
        )

    def orthogonality_loss_fn(
        self, embeddings: torch.Tensor, temperature_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculates the orthogonality loss between the embeddings and the
        conditioning tensor temperature_tensor in the embedding space.

        Args:
            embeddings: Embedding of current batch
            temperature_tensor: Conditioning of current batch

        Returns:
            Pearson correlation between embeddings and condition.
        """

        if not (embeddings.shape[0] > 1):
            error_msg = (
                f"Batch size must be greater than >1. Got size of {embeddings.shape[0]} instead."
            )
            raise ValueError(error_msg)

        temperature_tensor = temperature_tensor.view(-1, 1)
        z_centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        c_centered = temperature_tensor - temperature_tensor.mean(dim=0, keepdim=True)

        # Compute covariance for each embedding dimension
        cov = (z_centered * c_centered).mean(dim=0)

        # Compute standard deviations
        z_std = embeddings.std(dim=0)
        c_std = temperature_tensor.std(dim=0)

        # Pearson correlation for each embedding dimension
        corr = cov / (z_std * c_std + 1e-8)

        # Penalty: sum of absolute correlations
        return torch.mean(torch.abs(corr))

    @staticmethod
    def collate_bscans(batch: list[BScan]) -> dict:
        """
        Collate a list of channeled BScan data objects into a dictionary with
        timestamps and batched tensor of two Nx2 channels

        Args:
            batch: List of BScan objects to collate.

        Returns:
            Dictionary with batched tensor of shape (batch_size, 2*measurements, bscan length,
            ascan length) holding the BScan data and np.ndarray holding the corresponding
            timestamps.
        """

        out = compose_bscans_to_tensor(batch=batch)

        temperatures = np.array([bscan.temperature for bscan in batch])

        if temperatures is None:
            raise ValueError(
                "BScan objects must have temperature attribute for "
                "Conditional Emat ResNet AutoEncoder."
            )
        out["temperature_tensor"] = torch.from_numpy(temperatures).float()

        return out

    def _get_batch_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor]:
        """
        Forward-passes a single batch of a training/testing loop and returns the
        corresponding losses (total, reconstruction and orthogonality loss)
        tensors of that batch.

        Args:
            batch: Single batch from the loop.

        Returns:
            tuple[torch.Tensor]: Loss tensors of batch (total, reconstruction
                and orthogonality loss)
        """

        input_tensor = batch["input_tensor"].to(self.encoder.device)
        temperature_tensor = batch["temperature_tensor"].to(self.encoder.device)

        output_tensor, embeddings = self.forward_with_embedding(
            input_tensor=input_tensor,
            temperature_tensor=temperature_tensor,
        )

        reconstruction_loss = self.criterion(input_tensor, output_tensor)
        orthogonality_loss = self.orthogonality_loss_fn(
            embeddings=embeddings,
            temperature_tensor=temperature_tensor,
        )

        loss = (
            self.reconstruction_loss_scaling * reconstruction_loss
            + self.orthogonality_loss_scaling * orthogonality_loss
        )

        return loss, reconstruction_loss, orthogonality_loss
