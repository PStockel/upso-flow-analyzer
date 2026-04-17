"""Configurable AutoEncoder for ResNet models that are trained on EMAT data."""

import logging

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from flowanalyzer.backbone.configs import TrainingParamsConfig
from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.model.convertermodels.configurabledecoder import ConfigurableDecoder
from flowanalyzer.model.convertermodels.configurableencoder import ConfigurableEncoder
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.utils.arrayutils import compose_bscans_to_tensor
from flowanalyzer.utils.modelutils import BreakCriterion, get_training_scheduler


class EmatResNetAutoEncoder(BaseAutoEncoder):
    """Configurable ResNet AutoEncoder model for EMAT data."""

    input_size: list[int]
    input_channels: int
    base_channels: int
    num_stages: int
    blocks_per_stage: int
    embedding_size: int
    momentum: float
    weight_decay: float

    criterion: nn.Module
    encoder_cls = ConfigurableEncoder
    decoder_cls = ConfigurableDecoder
    encoder: ConfigurableEncoder
    decoder: ConfigurableDecoder

    def _initialize_model(
        self,
        input_size: list[int],
        input_channels: int,
        output_channels: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        embedding_size: int,
        **kwargs: dict,
    ):
        """
        Initialize the autoencoder model. The autoencoder uses the configurable
        encoder and decoder.

        Args:
            input_size (list[int]): Input size of tensor
            input_channels (int): Number of input channels
            output_channels (int): Number of output channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            embedding_size (int): Size of the embedding / encoding.
        """

        self.input_size = input_size
        self.input_channels = input_channels
        self.output_channels = output_channels

        self.base_channels = base_channels
        self.num_stages = num_stages

        self.blocks_per_stage = blocks_per_stage
        self.embedding_size = embedding_size

        self.criterion = nn.MSELoss()

        self.encoder = ConfigurableEncoder(
            input_size=self.input_size,
            input_channels=self.input_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

        self.decoder = ConfigurableDecoder(
            output_size=self.input_size,
            image_heights=self.encoder.image_heights,
            image_widths=self.encoder.image_widths,
            output_channels=self.output_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

    def train(  # TODO: fix signature
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        training_params: TrainingParamsConfig | None,
        logger: logging.Logger | None = None,
    ):
        """
        Train the encoder weights by SGD method (default) and MSELoss (default) and saves all
        trained parameters to model path.

        Args:
            train_dataloader: Dataloader of training data
            val_dataloader: Dataloader of validation data
            training_params: TrainingParamsConfig class with all parameters for training
                as attributes.
                - epochs: Number of epochs for training loop.
                - learning_rate: Learning rate for optimizer.
                - batch_size: Size of training batch. This parameter is used in the training op.
                - beta: beta factor of Kullback-Leibler divergence. This parameter is used in the
                    training op.
                - reconstruction_loss_scaling: Scaling of reconstruction loss.
                - orthogonality_loss_scaling: Scaling of orthogonality loss.
                - momentum: Momentum parameter of optimizer.
                - weight_decay: Weight decay parameter of optimizer.
                - scheduler_type: Type of scheduler. If 'None', no scheduling is used.
                - scheduler_step_size: Step size of StepLR (if used).
                - scheduler_gamma: Multiplicative factor of learning rate for StepLR or
                    ExponentialLR (if used).
                - scheduler_last_epoch: Last epoch of learning rate decay.
                - patience: Maximum epochs without improvement. If zero, early breaks are disabled.
            logger: Logger object for logging messages
        """

        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.SGD(
            params,
            lr=training_params.learning_rate,
            momentum=training_params.momentum,
            weight_decay=training_params.weight_decay,
        )

        scheduler = get_training_scheduler(
            optimizer=optimizer,
            scheduler_type=training_params.scheduler_type,
            scheduler_step_size=training_params.scheduler_step_size,
            scheduler_gamma=training_params.scheduler_gamma,
            scheduler_last_epoch=training_params.scheduler_last_epoch,
            logger=logger,
        )

        break_criterion = BreakCriterion(patience=training_params.patience)

        for epoch in range(training_params.epochs):
            if logger:
                logger.info(f"Starting epoch {epoch + 1}/{training_params.epochs}")

            self.encoder.train()
            self.decoder.train()

            running_loss = 0.0
            input_samples = 0

            for batch in train_dataloader:
                n_samples = batch["input_tensor"].shape[0]
                loss = self._get_batch_loss(batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * n_samples
                input_samples += n_samples

            if scheduler:
                old_lr = optimizer.param_groups[0]["lr"]
                scheduler.step()
                new_lr = optimizer.param_groups[0]["lr"]
                if new_lr != old_lr:
                    logger.info(
                        f"Learning rate modified by '{type(scheduler)}' from {old_lr} to {new_lr}."
                    )

            loss_dict_train = {
                "Total Loss": running_loss / input_samples,
            }
            loss_dict_val = self._calculate_loss_dict(dataloader=val_dataloader)

            self.log_metric_to_mlflow(
                metric_dict=loss_dict_train,
                evaluation_type="Training",
                logger=logger,
                step=epoch,
            )
            self.log_metric_to_mlflow(
                metric_dict=loss_dict_val,
                evaluation_type="Validation",
                logger=logger,
                step=epoch,
            )

            break_criterion.update(
                val_loss=loss_dict_val["Total Loss"],
                encoder=self.encoder,
                decoder=self.decoder,
                logger=logger,
            )

            if break_criterion.is_active() and break_criterion.is_met():
                self.encoder, self.decoder = break_criterion.load_best_states(
                    encoder=self.encoder, decoder=self.decoder
                )
                logger.info(f"Early stopping at epoch {epoch + 1}.")
                break

        train_example = next(iter(train_dataloader))
        input_tensor_example = train_example["input_tensor"].to(self.encoder.device)
        self.log_model(
            input_tensor=input_tensor_example,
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
        input_samples = 0

        with torch.no_grad():
            for _, batch in enumerate(dataloader):
                n_samples = batch["input_tensor"].shape[0]
                loss = self._get_batch_loss(batch)

                running_loss += loss.item() * n_samples
                input_samples += n_samples

        loss_dict = {
            "Total Loss": running_loss / input_samples,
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
        )

    @staticmethod
    def collate_bscans(
        batch: list[BScan],
    ) -> dict:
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
        return compose_bscans_to_tensor(batch=batch)

    def _get_batch_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Forward-passes a single batch of a training/testing loop and returns the
        corresponding loss tensor of that batch.

        Args:
            batch: Single batch from the loop.

        Returns:
            tuple[torch.Tensor]: Loss tensor of batch
        """

        input_tensor = batch["input_tensor"].to(self.encoder.device)

        bscans_reconstructed = self.forward(input_tensor)

        loss = self.criterion(input_tensor, bscans_reconstructed)

        return loss
