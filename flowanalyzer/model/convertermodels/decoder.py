"""Base class for decoder models."""

from abc import ABC, abstractmethod

from flowanalyzer.model.convertermodels.baseconverter import BaseConverterModel


class BaseDecoderModel(BaseConverterModel, ABC):
    """
    Base class for decoder models.
    Decoders are used to convert encoded data back into its original format.
    """

    output_size: tuple[int, int]
    output_channels: int
    embedding_size: int

    @abstractmethod
    def _initialize_model(
        self, output_size: tuple[int, int], output_channels: int, embedding_size: int, **kwargs
    ):
        """
        Initialize the Decoder model.

        Args:
            output_size (tuple[int, int]): SIze of decoder output, e.g., 128,103
            output_channels (int): Number of output channels, e.g., real and imaginary part (2).
            embedding_size (int): Size of the embedding / encoding.
        """
