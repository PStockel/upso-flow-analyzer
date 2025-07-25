"""Base encoder model class and functionalities"""

import os
from abc import ABC

import torch


class BaseConverterModel(torch.nn.Module, ABC):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    weights_path: str
    device: torch.device
    model: torch.nn.Module

    def __init__(self, weights_path: str, **kwargs):
        """
        Initializes the base model with a weights path.

        Args:
            weights_path (str): Path to the weights file.
        """
        super().__init__()
        self._initialize_model(**kwargs)
        self.weights_path = weights_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if os.path.exists(self.weights_path):
            self.load_weights()
        else:
            self.save_weights()
        self.model.to(self.device)

    def _initialize_model(self, **kwargs):
        """
        Initializes the model.
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Forward method of Encoder.

        Args:
            x: Input tensor

        Returns:
            x (torch.tensor): Output tensor
        """

        raise NotImplementedError("Forward method must be implemented in subclasses.")

    def save_weights(self):
        """
        Save the encoder weights to a file.
        This method should be called after training or initializing the encoder.
        """

        torch.save(
            self.model.state_dict(),
            self.weights_path,
        )

    def load_weights(self) -> None:
        """
        Load the weights for the model form file
        This method is called after the initialization of the encoder.
        """

        try:
            self.model.load_state_dict(
                torch.load(
                    self.weights_path,
                    weights_only=True,
                    map_location=self.device,
                )
            )
        except Exception as error:
            raise Exception(f"Loading pretrained encoder weights failed. {error}") from error
