"""Postprocessing functions for EMAT sensor data."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames


class EmbeddingPostprocessionParameters:
    """
    Class to hold postprocessing parameters for embeddings to reduce their dimensionality
    using PCA.
    """

    embedding_list: list[np.ndarray[float]]
    pca: PCA
    dims_to_keep: int

    def __init__(
        self,
        embedding_list=None,
        pca: PCA = PCA(),
        dims_to_keep: int = 2,
    ):
        """
        Initialize the EmbeddingPostprocessionParameters instance.

        Args:
            dims_to_keep: Number of dimensions to keep after PCA.
            embedding_list: List of embeddings to be used for postprocessing.
            pca: PCA instance for dimensionality reduction.
        """
        self.dims_to_keep = dims_to_keep
        self.embedding_list = embedding_list if embedding_list else []
        self.pca = pca

    @classmethod
    def get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.postprocessing_routine.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the postprocessing parameters.
        """
        return Path(*[subdir, Dirnames.parameters, Filenames.postprocessing_parameters_embedding])

    def as_dict(self) -> dict:
        """
        Convert the EmbeddingPostprocessionParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the postprocessing parameters.
        """
        return {
            "embedding_list": self.embedding_list,
            "pca": self.pca,
            "dims_to_keep": self.dims_to_keep,
        }

    def update(
        self,
        embeddings: list[Embedding],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Updates the EmbeddingPostprocessionParameters instace by adding 'embeddings' to
        the 'embedding_list' and refitting the PCA class again to the updated
        'embedding_list.

        Args:
            data_storage: The data storage backend to use for saving the parameters.
            embeddings: List of embedding objects containing the embedding data.
            subdir: Subdirectory where the parameters should be saved.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages. Optional defaults to None.
        """

        for embedding in embeddings:
            current_embedding_data = embedding.embedding_data.flatten()
            self.embedding_list.append(current_embedding_data)

        self.pca.fit(self.embedding_list)

        log_msg = f"Postprocessing parameters updated for {len(embeddings)} Embeddings."
        logger.info(log_msg) if logger else print(log_msg)


def reduce_embeddings(
    embeddings: list[Embedding],
    postprocessing_parameters: EmbeddingPostprocessionParameters,
    logger: Optional[logging.Logger] = None,
) -> list[Embedding]:
    """
    Reduces the embedding dimensions to the selected embeddings as found in the PCA
    of the EmbeddingPostprocessionParameters instance. If the 'dims_to_keep' parameter
    is larger than the original size of the embeddings, all PCA components are
    returned.

    Args:
        embeddings: List of embeddings to reduce.
        postprocessing_parameters: EmbeddingPostprocessionParameters instance containing the PCA
            and number of dimensions to keep.
        logger: A logger object to use for logging messages.

    Returns:
        list[Embedding]: List of reduced embeddings.
    """

    log_msg = (
        f"Reducing {len(embeddings)} embeddings to {postprocessing_parameters.dims_to_keep} "
        f"dimensions using PCA."
    )
    logger.info(log_msg) if logger else print(log_msg)
    embeddings_reduced = []

    for embedding in embeddings:
        current_embedding_data = embedding.embedding_data.reshape(1, -1)
        try:
            current_embedding_data = postprocessing_parameters.pca.transform(current_embedding_data)
        except AttributeError:
            error_msg = (
                "Could not perform PCA transform. Make sure the postprocessing parameters "
                "have been fitted and could be loaded."
            )
            logger.error(error_msg) if logger else print(error_msg)
            raise Exception(error_msg)

        current_embedding_data = current_embedding_data[:, : postprocessing_parameters.dims_to_keep]

        embedding_reduced = Embedding(
            timestamp=embedding.timestamp,
            embedding_data=current_embedding_data,
            source_file=embedding.source_file,
        )

        embeddings_reduced.append(embedding_reduced)

    return embeddings_reduced
