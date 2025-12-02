"""This module provides functionality for normalizing and de-normalizing embedding data"""

from pathlib import Path
from typing import Optional

import numpy as np

from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.arrayutils import norm_to_standard
from flowanalyzer.utils.filenames import Dirnames, Filenames


class EmbeddingNormalizationParameters:
    """
    Class to hold normalization parameters for embedding data.
    """

    embedding_shift: np.ndarray
    embedding_scale: np.ndarray
    dims_to_ignore: np.ndarray
    scale_metric: str
    relative_noise_floor: float

    def __init__(
        self,
        embedding_shift: Optional[np.ndarray] = np.array([[0.0]]),
        embedding_scale: Optional[np.ndarray] = np.array([[1.0]]),
        dims_to_ignore: Optional[np.ndarray] = np.array([[]]),
        scale_metric: str = "std",
        relative_noise_floor: float = 0.1,
    ):
        """
        Initialize the EmbeddingNormalizationParameters instance.

        Args:
            embedding_shift: Shift value (e.g., mean or median) for embedding normalization,
                as a NumPy array. Default to a 1x1 zero array.
            embedding_scale: Scale value (e.g., std: standard deviation or iqr: interquartile range)
                for embedding normalization, as a NumPy array. Default to a 1x1 array with value 1.
            dims_to_ignore: Indices to clip embedding values, as a NumPy array.
                Default to an empty array.
            scale_metric: Define which metric should be used for scaling the flow.
                Can be either 'std' (standard deviation) or 'iqr' (interquartile range)
            relative_noise_floor: Factor to determine low-variance features for clipping.
        """

        self.embedding_shift = embedding_shift
        self.embedding_scale = embedding_scale
        self.dims_to_ignore = dims_to_ignore
        self.scale_metric = scale_metric
        self.relative_noise_floor = relative_noise_floor

    @classmethod
    def get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as
        subdir/Dirnames.parameters/Filenames.normalization_parameters_embedding.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
        Returns:
            Path to the file path for the normalization parameters.
        """
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.normalization_parameters_embedding,
            ]
        )

    def as_dict(self) -> dict:
        """
        Convert the EmbeddingNormalizationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {
            "embedding_shift": self.embedding_shift,
            "embedding_scale": self.embedding_scale,
            "dims_to_ignore": self.dims_to_ignore,
            "scale_metric": self.scale_metric,
            "relative_noise_floor": self.relative_noise_floor,
        }

    def update(self, embeddings: list[Embedding]):
        """
        Update the normalization parameters based on the provided embedding data.

        Args:
            embeddings: List of Embedding objects containing the embedding data to use for
                fitting.
        """
        embeddings_array = np.array([embedding.embedding_data for embedding in embeddings])

        if self.scale_metric == "iqr":
            self.embedding_shift = np.median(embeddings_array, axis=0, keepdims=True)
            self.embedding_scale = np.percentile(
                embeddings_array, 75, axis=0, keepdims=True
            ) - np.percentile(embeddings_array, 25, axis=0, keepdims=True)
        elif self.scale_metric == "std":
            self.embedding_shift = np.mean(embeddings_array, axis=0, keepdims=True)
            self.embedding_scale = np.std(embeddings_array, axis=0, keepdims=True)
        else:
            raise ValueError(
                f"'scale_metric' must be either 'std' or 'iqr'. Got {self.scale_metric}"
            )

        mean_scale = np.mean(self.embedding_scale)

        self.dims_to_ignore = np.argwhere(
            np.squeeze(self.embedding_scale) < mean_scale * self.relative_noise_floor
        )


def normalize_embeddings(
    embeddings: list[Embedding],
    normalization_parameters: EmbeddingNormalizationParameters,
) -> list[Embedding]:
    """
    Normalize the embedding data using the shift and scale values from the normalization parameters.

    Args:
        embeddings: The embedding data to normalize.
        normalization_parameters: EmbeddingNormalizationParameters object containing the
            normalization parameters (shift and scale).

    Returns:
        list[Embedding]: The normalized data.
    """

    embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
    embedding_array = norm_to_standard(
        array=embedding_array,
        mean=normalization_parameters.embedding_shift,
        std=normalization_parameters.embedding_scale,
    )
    embedding_array[:, normalization_parameters.dims_to_ignore] = 0.0
    embedding_array = np.nan_to_num(embedding_array, nan=0.0)

    normalized_embeddings = [
        Embedding(
            timestamp=embedding.timestamp,
            embedding_data=embedding_array[idx],
            source_file=embedding.source_file,
        )
        for idx, embedding in enumerate(embeddings)
    ]

    return normalized_embeddings
