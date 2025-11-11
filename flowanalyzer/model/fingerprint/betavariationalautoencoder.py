"""Configurable BetaVariationalAutoEncoder for ResNet models that are trained on EMAT data."""

import mlflow
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from flowanalyzer.model.convertermodels.configurablevariationalencoder import (
    ConfigurableVariationalEncoder,
)
from flowanalyzer.model.fingerprint.ematresnetautoencoder import EmatResNetAutoEncoder


class BetaVariationalAutoEncoder(EmatResNetAutoEncoder):
    """
    Configurable beta-Variational-AutoEncoder model for EMAT data.
    This autoencoder maps the Bscans on a Gaussian probability
    distribution in latent space, which encourages the model to
    learn a disentangled represantation of the Bscans, i.e.,
    the embedding features contain human-readible information.
    """

    beta: float

    encoder_cls = ConfigurableVariationalEncoder
    encoder: ConfigurableVariationalEncoder

    def _initialize_model(  # noqa: PLR0913
        self,
        input_size: tuple[int, int],
        input_channels: int,
        output_channels: int,
        base_channels: int,
        num_stages: int,
        blocks_per_stage: int,
        embedding_size: int,
        beta: float,
        **kwargs: dict,
    ):
        """
        Initialize the beta-Variational-AutoEncoder. The beta-Variational-AutoEncoder
        uses the configurable encoder and decoder.

        Args:
            input_size (tuple[int, int]): Input size of tensor
            input_channels (int): Number of input channels
            output_channels (int): Number of output channels
            base_channels (int): Number of base channels
            num_stages (int): Number of stages
            blocks_per_stage (int): Number of residual blocks per stage
            embedding_size (int): Size of the embedding / encoding.
            beta (float): Beta parameter for model training.
        """

        super()._initialize_model(
            input_size=input_size,
            input_channels=input_channels,
            output_channels=output_channels,
            base_channels=base_channels,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            embedding_size=embedding_size,
            **kwargs,
        )

        self.beta = beta

        self.encoder = ConfigurableVariationalEncoder(
            input_size=self.input_size,
            input_channels=self.input_channels,
            base_channels=self.base_channels,
            num_stages=self.num_stages,
            blocks_per_stage=self.blocks_per_stage,
            embedding_size=self.embedding_size,
        )

    def forward_with_mean_and_log_var(self, input_tensor: torch.tensor) -> tuple[torch.tensor]:
        """
        Forward method of beta-Variational-AutoEncoder.

        Args:
            input_tensor: Input tensor

        Returns:
            Reconstructed bscans (decoded_tensor)
            Mean of outputs (mu)
            Logarithmic variance of outputs (log_var)
        """

        mu, log_var = self.encoder.forward_with_log_var(input_tensor)
        z = self.reparameterize(mu, log_var)
        decoded_tensor = self.decoder(z)

        return decoded_tensor, mu, log_var

    def reparameterize(self, mu: torch.tensor, log_var: torch.tensor) -> torch.tensor:
        """
        Apply the reparameterization trick to encoder output.

        Args:
            mu: Mean of embedding distribution
            log_var: Logarithmic variance of embedding distribution

        Return:
            Sampled output from embedding distribution
        """

        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)

        return mu + eps * std

    def loss_function(
        self,
        bscans_reconstructed: torch.tensor,
        train_bscans_batched: torch.tensor,
        mu: torch.tensor,
        log_var: torch.tensor,
    ) -> torch.tensor:
        """
        Apply the Kullback-Leibler-divergence loss.

        Args:
            bscans_reconstructed: Reconstruction of Bscan image
            train_bscans_batched: Original Bscan image
            mu: Mean of embedding distribution
            log_var: Logarithmit variance of embedding distribution

        Return:
            KL-divergence loss
        """

        recon_loss = nn.functional.mse_loss(
            bscans_reconstructed, train_bscans_batched, reduction="mean"
        )
        kl_div = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

        return recon_loss + self.beta * kl_div

    def train(  # noqa: PLR0913  # TODO: fix signature
        self,
        epochs: int,
        batch_size: int,
        learning_rate: float,
        tags: dict[str, str],
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        logger=None,
    ):
        """
        Train the encoder weights of the beta-VAE by Kullback-Leibler-divergence method and saves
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
        params["beta"] = self.beta

        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.Adam(params, lr=learning_rate, weight_decay=1e-4)

        for epoch_idx in range(epochs):
            if logger:
                logger.info(f"Starting epoch {epoch_idx + 1}/{epochs}")

            self.encoder.train()
            self.decoder.train()

            for _, (train_bscans_batched, _) in enumerate(train_dataloader):
                train_bscans_batched = train_bscans_batched.to(self.encoder.device)  # noqa: PLW2901

                bscans_reconstructed, mu, log_var = self.forward_with_mean_and_log_var(
                    train_bscans_batched
                )

                loss = self.loss_function(
                    bscans_reconstructed=bscans_reconstructed,
                    train_bscans_batched=train_bscans_batched,
                    mu=mu,
                    log_var=log_var,
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            mlflow.log_metric("loss", loss.item(), step=epoch_idx)

            val_loss = self._calculate_loss(data_loader=val_dataloader)
            mlflow.log_metric("val loss", val_loss, step=epoch_idx)

        train_data_example = next(iter(train_dataloader))[0]
        self.log_model(input_tensor=train_data_example, artifact_path=self.name)

    def _calculate_loss(
        self,
        data_loader: DataLoader,
    ):
        """
        Calculate the loss over a given data loader.

        Args:
            data_loader: DataLoader for the dataset.

        Returns:
            float: The average loss over the dataset.
        """

        self.encoder.eval()
        self.decoder.eval()

        loss = 0.0
        batch_idx = -1
        with torch.no_grad():
            for batch_idx, (bscans_batched, _) in enumerate(data_loader):
                bscans_batched = bscans_batched.to(self.encoder.device)  # noqa: PLW2901

                mu, log_var = self.encoder.forward_with_log_var(bscans_batched)
                z = self.reparameterize(mu, log_var)
                bscans_reconstructed = self.decoder(z)

                loss += self.loss_function(
                    bscans_reconstructed=bscans_reconstructed,
                    train_bscans_batched=bscans_batched,
                    mu=mu,
                    log_var=log_var,
                ).item()

        loss /= batch_idx + 1
        return loss
