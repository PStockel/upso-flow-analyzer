"""Utility functions for model handling in FlowAnalyzer."""

import logging

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import ExponentialLR, LRScheduler, StepLR

from flowanalyzer.model.convertermodels.decoder import BaseDecoderModel
from flowanalyzer.model.convertermodels.encoder import BaseEncoderModel


def get_activation_fn(name: str = "relu", **kwargs) -> nn.Module:
    """Get activation function by name with support for keyword arguments.

    Args:
        name: Name of the activation function (default: "relu")
        **kwargs: Keyword arguments to pass to the activation function constructor

    Returns:
        An instance of the requested activation function

    Raises:
        ValueError: If the activation function name is not supported
    """
    activation_functions = {
        "relu": nn.ReLU,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "selu": nn.SELU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }

    if name.lower() in activation_functions:
        return activation_functions[name](**kwargs)
    else:
        raise ValueError(
            f"Activation function '{name}' is not supported. "
            f"Supported functions: {', '.join(activation_functions.keys())}"
        )


def get_training_scheduler(
    optimizer: Optimizer,
    scheduler_type: str,
    scheduler_step_size: int,
    scheduler_gamma: float,
    scheduler_last_epoch: int,
    logger: logging.Logger | None = None,
) -> LRScheduler | None:
    """
    Provide the learning rate scheduler for fingerprint model training based
    on the 'training_params', which holds the type and parameters of the
    scheduler.

    Args:
        optimizer: Optimizer instance of current training run
        scheduler_type: Type of scheduler, either "step" or "exponential" are supported
        scheduler_step_size: Size of step size without learning rate decay
        scheduler_gamma: Multiplicative factor of learning rate decay
        scheduler_last_epoch: Last epoch of learning rate decay
        logger: Logger object for logging messages

    Returns:
        Learning rate scheduler or 'None'

    Raises:
        ValueError: If unknown 'scheduler_type' parameter is provided
    """

    if scheduler_type == "step":
        return StepLR(
            optimizer=optimizer,
            step_size=scheduler_step_size,
            gamma=scheduler_gamma,
            last_epoch=scheduler_last_epoch,
        )
    elif scheduler_type == "exponential":
        return ExponentialLR(optimizer=optimizer, gamma=scheduler_gamma)
    elif scheduler_type == "identity":
        return IdentityLR(optimizer=optimizer)
    else:
        raise ValueError(f"No valid scheduler type provided with {scheduler_type}.")


class IdentityLR(LRScheduler):
    """Scheduler that leaves learning rates unchanged."""

    def __init__(self, optimizer):
        """Initialize the IdentityLR instance"""
        super().__init__(optimizer, last_epoch=-1)

    def get_lr(self):
        """
        Return the initial LR for each param group.
        """
        if not self._get_lr_called_within_step:
            raise RuntimeError("get_lr() should be called via step().")
        return [group["lr"] for group in self.optimizer.param_groups]


class BreakCriterion:
    """Class that monitors the best weights for encoders and decoders."""

    epochs_without_improve: int
    best_val_loss: float
    best_encoder_state: dict
    best_decoder_state: dict
    patience: int
    device: torch.device
    is_active_flag: bool
    is_met_flag: bool

    def __init__(self, patience: int):
        """
        Initialize the BreakCriterion instance.

        Args:
            patience: Number of epochs without validation loss improvements
                that are tolerated.
        """

        self.patience = patience
        self.epochs_without_improve = 0
        self.best_val_loss = float("inf")
        self.eps = 1e-9
        self.device = torch.device("cpu")

        self.is_active_flag = patience > 0
        self.is_met_flag = False

    def update(
        self,
        val_loss: float,
        encoder: BaseEncoderModel,
        decoder: BaseDecoderModel,
        logger: logging.Logger | None = None,
    ):
        """
        Update the state of the BreakCriterion instance by comparing the best validation
        loss to the recent validation loss. If the recent is lower, the weights
        of the decoder and encoder are stored in the BreakCriterion instance. If no
        improvement occurs for at least the 'patience' number, this function returns
        'True'. Else, this function returns 'False',

        Args:
            val_loss: Validation loss during training
            encoder: Encoder model which weights are saved
            decoder: Decoder model which weights are saved
            logger: Logger object for logging messages
        """

        if encoder.device != decoder.device:
            logger.warning(f"Non-matching devices ({encoder.device=} and {decoder.device=}) found.")
        self.device = encoder.device

        if val_loss + self.eps < self.best_val_loss:
            self.best_val_loss = val_loss
            self.epochs_without_improve = 0

            self.best_encoder_state = {
                k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()
            }
            self.best_decoder_state = {
                k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()
            }
            logger.info(f"Validation loss improved to {self.best_val_loss:.4f}.")

        else:
            self.epochs_without_improve += 1

        self.is_met_flag = self.epochs_without_improve >= self.patience

    def load_best_states(
        self, encoder: BaseEncoderModel, decoder: BaseDecoderModel
    ) -> tuple[BaseEncoderModel, BaseDecoderModel]:
        """
        Loads the weights which produce the mimimum validation loss for the
        given encoder and decoder model. Furthermore, the weights are pushed
        to the device stored in the BreakCriterion instance.

        Args:
            encoder: Encoder model for which the best weights are loaded.
            decoder: Decoder model for which the best weights are loaded.

        Returns:
            Tuple of encoder and decoder with best weights.
        """

        encoder.load_state_dict(self.best_encoder_state)
        decoder.load_state_dict(self.best_decoder_state)

        encoder.to(self.device)
        decoder.to(self.device)

        return encoder, decoder

    def is_active(self) -> bool:
        """
        Check whether the break criterion is active.

        Returns:
            Boolean flag whether the break criterion is active.
        """
        return self.is_active_flag

    def is_met(self) -> bool:
        """
        Check whether the break criterion is met.

        Returns:
            Boolean flag whether the break criterion is met.
        """
        return self.is_met_flag
