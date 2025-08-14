"""Postprocessing functions for EMAT sensor data."""

import io
import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA

from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Filenames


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
    def _get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.postprocessing_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the postprocessing parameters.
        """
        return Path(*[subdir, Dirnames.parameters, Filenames.postprocessing_parameters])

    def as_dict(self) -> dict:
        """
        Convert the PostprocessingParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the postprocessing parameters.
        """
        return {"embedding_list": self.embedding_list, "pca": self.pca}

    def save(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Save the postprocessing parameters to a file.
        Output path is defined as subdir/Dirnames.parameters/Filenames.postprocessing_parameters.

        Args:
            data_storage: The data storage backend to use for saving the parameters.
            subdir: Subdirectory where the parameters should be saved.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """

        file_path = self._get_file_path(subdir)
        with io.BytesIO() as buffer:
            np.save(buffer, self.as_dict(), allow_pickle=True)
            buffer.seek(0)
            data_storage.mkdir(file_path.parent, exist_ok=True)
            data_storage.put(file_path, buffer)
        if logger:
            logger.info(f"Postprocessing parameters saved to: {file_path}")

    @classmethod
    def load(
        cls,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ) -> "PostprocessingParameters":
        """
        Load the postprocessing parameters from a file and return a
        PostprocessingParameters instance.

        Args:
            data_storage: The data storage backend to use for loading the parameters.
            subdir: Subdirectory where the parameters should be loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.

        Returns:
            PostprocessingParameters: An instance of PostprocessingParameters
                                      with loaded data, or a new instance if
                                      the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path(subdir)
        try:
            with data_storage.get(file_path) as data:
                loaded_data = np.load(data, allow_pickle=True).item()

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

    def reset(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Reset the postprocessing parameters by saving a new, default instance in the file.

        Args:
            data_storage: The data storage backend to use for saving the parameters.
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """
        self.__init__()
        self.save(data_storage=data_storage, subdir=subdir, logger=logger)
        log_msg = f"Postprocessing parameters reset to default values: {self.as_dict()}"
        logger.info(log_msg) if logger else print(log_msg)

    def update(
        self,
        data_storage: DataStorage,
        embeddings: list[Embedding],
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Updates the postprocessing parameters of a file.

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

        self.save(data_storage=data_storage, subdir=subdir, logger=logger)
        log_msg = f"Postprocessing parameters updated and saved for {len(embeddings)} Embeddings."
        logger.info(log_msg) if logger else print(log_msg)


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
            source_file=embedding.source_file,
        )

        embeddings_reduced.append(embedding_reduced)

    return embeddings_reduced
