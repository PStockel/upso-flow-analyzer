"""Base class for encoder models."""

from abc import ABC, abstractmethod

from flowanalyzer.model.convertermodels.baseconverter import BaseConverterModel


class BaseEncoderModel(BaseConverterModel, ABC):
    """
    Base class for encoder models.
    Encoders are used to convert data into a format suitable for training models.
    """

    input_size: tuple[int, int]
    input_channels: int
    embedding_size: int

    @abstractmethod
    def _initialize_model(
        self, input_size: tuple[int, int], input_channels: int, embedding_size: int, **kwargs
    ):
        """
        Initialize the Encoder model.

        Args:
            input_size (tuple[int, int]): Size of encoder input, e.g., 128,103
            input_channels (int): Number of input channels, e.g., real and imaginary part (2).
            embedding_size (int): Size of the embedding / encoding.
        """
