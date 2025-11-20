"""Configurable BetaVariationalAutoEncoder for ResNet models that are trained on EMAT data."""

import torch
from torch import optim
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

    def forward_with_mean_and_log_var(self, input_tensor: torch.Tensor) -> tuple[torch.Tensor]:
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

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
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

    def kl_loss_function(
        self,
        mu: torch.Tensor,
        log_var: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply the Kullback-Leibler-divergence loss.

        Args:
            bscans_reconstructed: Reconstruction of Bscan image
            input_tensor: Original Bscan image
            mu: Mean of embedding distribution
            log_var: Logarithmit variance of embedding distribution

        Return:
            KL-divergence loss
        """

        kl_div = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

        return kl_div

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
        Train the encoder weights of the beta-VAE by Kullback-Leibler-divergence method and saves
        trained parameters to model path.

        Args:
            epochs: Number of epochs for training
            batch_size: Size of each training batch
            learning_rate: Learning rate of optimizer
            train_dataloader: Dataloader of training data
            val_dataloader: Dataloader of validation data
            logger: Datalogger
        """

        params = self.to_params_dict()
        params["epochs"] = epochs
        params["batch_size"] = batch_size
        params["learning_rate"] = learning_rate
        params["weight_decay"] = self.weight_decay
        params["beta"] = self.beta

        params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        optimizer = optim.Adam(params, lr=learning_rate, weight_decay=self.weight_decay)

        for epoch_idx in range(epochs):
            if logger:
                logger.info(f"Starting epoch {epoch_idx + 1}/{epochs}")

            self.encoder.train()
            self.decoder.train()

            running_loss = 0.0
            running_reconstruction_loss = 0.0
            running_kl_loss = 0.0
            input_samples = 0

            for _, batch in enumerate(train_dataloader):
                n_samples = batch["input_tensor"].shape[0]
                loss, reconstruction_loss, kl_loss = self._get_batch_loss(batch=batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * n_samples
                running_reconstruction_loss += reconstruction_loss.item() * n_samples
                running_kl_loss += kl_loss.item() * n_samples
                input_samples += n_samples

            loss_dict_train = {
                "Total Loss": running_loss / input_samples,
                "Reconstruction Loss": running_reconstruction_loss / input_samples,
                "KL Loss": running_kl_loss / input_samples,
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
        self.log_model(input_tensor=input_tensor_example, artifact_path=self.name)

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
        running_kl_loss = 0.0
        input_samples = 0

        with torch.no_grad():
            for _, batch in enumerate(dataloader):
                n_samples = batch["input_tensor"].shape[0]
                loss, reconstruction_loss, kl_loss = self._get_batch_loss(batch=batch)

                running_loss += loss.item() * n_samples
                running_reconstruction_loss += reconstruction_loss.item() * n_samples
                running_kl_loss += kl_loss.item() * n_samples
                input_samples += n_samples

        loss_dict = {
            "Total Loss": running_loss / input_samples,
            "Reconstruction Loss": running_reconstruction_loss / input_samples,
            "KL Loss": running_kl_loss / input_samples,
        }

        return loss_dict

    def _get_batch_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor]:
        """
        Forward-passes a single batch of a training/testing loop and returns the
        corresponding losses (total, reconstruction and KL loss) tensors of that
        batch.

        Args:
            batch: Single batch from the loop.

        Returns:
            tuple[torch.Tensor]: Loss tensors of batch (total, reconstruction
                and KL loss)
        """

        input_tensor = batch["input_tensor"].to(self.encoder.device)

        bscans_reconstructed, mu, log_var = self.forward_with_mean_and_log_var(input_tensor)

        reconstruction_loss = self.criterion(bscans_reconstructed, input_tensor)
        kl_loss = self.kl_loss_function(mu=mu, log_var=log_var)

        loss = reconstruction_loss + self.beta * kl_loss

        return loss, reconstruction_loss, kl_loss
