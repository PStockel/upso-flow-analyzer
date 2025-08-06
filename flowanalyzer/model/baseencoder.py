"""Base encoder model class and functionalities"""

import io
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.file import ModelFile
from flowanalyzer.utils.filenames import Filenames


class BaseConverterModel(torch.nn.Module, ABC):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    id: str
    file: ModelFile
    device: torch.device
    model: torch.nn.Module

    def __init__(self, model_storage: DataStorage, model_id: str, **kwargs):
        """
        Initializes the base model with a weight path.

        Args:
            model_storage (DataStorage): Storage instance for the model.
            model_id (str): Unique identifier for the model.
            **kwargs: Additional keyword arguments for model initialization.
        """
        self.id = model_id
        self.file = ModelFile(model_storage=model_storage, filepath=self.get_path())
        super().__init__()
        self._initialize_model(**kwargs)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.file.model_storage.exists(self.get_path()):
            self.load_weights()
        else:
            self.save_weights()
        self.model.eval()
        self.model.to(self.device)

    @abstractmethod
    def _initialize_model(self, **kwargs):
        """
        Initializes the model.
        """
        raise NotImplementedError("Model initialization must be implemented in subclasses.")

    @abstractmethod
    def get_path(self) -> Path:
        """
        Returns the directory path for the model (weight file).

        Returns:
            Path: Path to the model (weight file).
        """
        return Path(*[self.id, self.weights_path])

    @abstractmethod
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

        with io.BytesIO() as buffer:
            torch.save(self.model.state_dict(), buffer)
            buffer.seek(0)

            self.file.model_storage.put(data=buffer, path=self.get_path())

    def load_weights(self) -> None:
        """
        Load the weights for the model form file
        This method is called after the initialization of the encoder.
        """
        try:
            with self.file.model_storage.get(self.get_path()) as file:
                self.model.load_state_dict(
                    torch.load(file, weights_only=True, map_location=self.device)
                )
        except Exception as error:
            raise Exception(f"Loading pretrained encoder weights failed. {error}") from error


class BaseEncoderModel(BaseConverterModel, ABC):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    def get_path(self) -> Path:
        """
        Returns the directory path for the model (weight file).

        Returns:
            Path: Path to the model (weight file).
        """
        return Path(*[self.id, Filenames.encoder_weights])


class BaseDecoderModel(BaseConverterModel, ABC):
    """
    Base class for decoder models.
    Decoders are used to convert encoded data back into its original format.
    """

    def get_path(self) -> Path:
        """
        Returns the directory path for the model (weight file).

        Returns:
            Path: Path to the model (weight file).
        """
        return Path(*[self.id, Filenames.decoder_weights])
