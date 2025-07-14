"""Postprocessing functions for EMAT sensor data."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.locations import get_data_path


class PostprocessingParameters:
    """
    Class to hold postprocessing parameters.
    """

    embedding_list: list[np.ndarray[float]]
    pca: PCA

    def __init__(self, embedding_list=None, pca: PCA = PCA()):
        """
        Initialize the PostprocessingParameters instance.

        Args:
            embedding_list: List of embeddings to be used for postprocessing.
            pca: PCA instance for dimensionality reduction.
        """
        self.embedding_list = embedding_list if embedding_list else []
        self.pca = pca

    @classmethod
    def _get_file_path(cls) -> Path:
        """Helper class method to get the common save/load file path."""
        data_path = Path(get_data_path())
        return data_path / Dirnames.model / Filenames.postprocessing_parameters

    def as_dict(self) -> dict:
        """
        Convert the PostprocessingParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the postprocessing parameters.
        """
        return {"embedding_list": self.embedding_list, "pca": self.pca}

    def save(self, logger: Optional[logging.Logger] = None):
        """
        Save the postprocessing parameters to a file.

        Args:
            logger: A logger object to use for logging messages.
        """

        file_path = self._get_file_path()
        file_path.parent.mkdir(parents=True, exist_ok=True)

        np.save(file_path, self.as_dict(), allow_pickle=True)
        if logger:
            logger.info(f"Postprocessing parameters saved to: {file_path}")

    @classmethod
    def load(cls, logger: Optional[logging.Logger] = None) -> "PostprocessingParameters":
        """
        Load the postprocessing parameters from a file and return a
        PostprocessingParameters instance.

        Args:
            logger: A logger object to use for logging messages.

        Returns:
            PostprocessingParameters: An instance of PostprocessingParameters
                                     with loaded data, or a new instance if
                                     the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path()
        try:
            loaded_data = np.load(file_path, allow_pickle=True).item()
            log_msg = f"Postprocessing parameters loaded from: {file_path}"
            logger.info(log_msg) if logger else print(log_msg)
            return cls(**loaded_data)
        except FileNotFoundError:
            error_msg = (
                f"Postprocessing parameters file not found at {file_path}. Returning new instance."
            )
            logger.warning(error_msg) if logger else print(error_msg)
            return cls()
        except Exception as e:
            error_msg = f"Failed to load postprocessing parameters from {file_path}: {e}."
            logger.error(error_msg)
            raise Exception(error_msg)

    def reset(self, logger: Optional[logging.Logger] = None):
        """
        Reset the postprocessing parameters of a file by saving a new, default instance.

        Args:
            logger: A logger object to use for logging messages.
        """

        self.__init__()
        self.save(logger=logger)
        log_msg = f"Postprocessing parameters reset to default values: {self.as_dict()}"
        logger.info(log_msg) if logger else print(log_msg)

    def update(self, embeddings: list[Embedding], logger: Optional[logging.Logger] = None):
        """
        Updates the postprocessing parameters of a file.

        Args:
            embeddings: List of embedding objects containing the embedding data.
            logger: A logger object to use for logging messages.
        """

        for embedding in embeddings:
            current_embedding_data = embedding.embedding_data.flatten()
            self.embedding_list.append(current_embedding_data)

        self.pca.fit(self.embedding_list)

        self.save(logger=logger)
        log_msg = f"Postprocessing parameters updated and saved for {len(embeddings)} Embeddings."
        logger.info(log_msg) if logger else print(log_msg)


# TODO: what does max_dims mean? It is not used in the function.
def reduce_embeddings(
    embeddings: list[Embedding],
    pca: PCA,
    dims_to_keep: int,
    logger: Optional[logging.Logger] = None,
) -> list[Embedding]:
    """
    Reduces the embedding dimensions to the selected embeddings as found in the pca
    of the postprocessing_parameters.

    Args:
        embeddings: List of embeddings to reduce.
        pca: PCA class from sklearn.decomposition library
        dims_to_keep: Number of dimensions of output embeddings
        logger: A logger object to use for logging messages.

    Returns:
        list[Embedding]: List of reduced embeddings.
    """

    log_msg = f"Reducing {len(embeddings)} embeddings to {dims_to_keep} dimensions using PCA."
    logger.info(log_msg) if logger else print(log_msg)
    embeddings_reduced = []

    for embedding in embeddings:
        current_embedding_data = embedding.embedding_data.reshape(1, -1)
        current_embedding_data = pca.transform(current_embedding_data)

        current_embedding_data = current_embedding_data[:, :dims_to_keep]

        embedding_reduced = Embedding(
            timestamp=embedding.timestamp,
            embedding_data=current_embedding_data,
            scr_file=embedding.scr_file,
        )

        embeddings_reduced.append(embedding_reduced)

    return embeddings_reduced
