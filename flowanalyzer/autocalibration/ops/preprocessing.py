"""This module contains the PreprocessingParameters class and related functions used for
preprocessing the embeddings before applying the autocalibration model.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from flowanalyzer.autocalibration.config import PreprocessingConfig
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensordata.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.locations import get_data_path


def get_corr(v1, v2):
    """Calculate the correlation between two vectors.
    Args:
        v1 (np.ndarray): First vector.
        v2 (np.ndarray): Second vector.
    Returns:
        float: Correlation coefficient between the two vectors.
    """
    corr = np.dot(v1, v2)
    if corr != 0:
        corr = corr / np.linalg.norm(v1) / np.linalg.norm(v2)
    return corr


class PreprocessingParameters:
    """
    Class to hold preprocessing parameters for different phases.
    """

    feature_indices: dict[str, list[int]]

    def __init__(self, feature_indices: Optional[dict[str, list[int]]] = {}):
        """
        Initialize the Autocalibration Preprocessing Parameters instance.

        Args:
        feature_indices: indexes of features to extract.
        """
        self.feature_indices = feature_indices

    @classmethod
    def _get_file_path(cls) -> Path:
        """Helper class method to get the common save/load file path."""
        data_path = Path(get_data_path())
        return (
            data_path
            / Dirnames.autocalibration_model
            / Filenames.autocalibration_preprocessing_parameters
        )

    def as_dict(self) -> dict[dict[str, list[int]]]:
        """
        Convert the PreprocessingParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the preprocessing parameters.
        """
        return {"feature_indices": self.feature_indices}

    def save(self, logger: Optional[logging.Logger] = None):
        """
        Save the preprocessing parameters to a file.

        Args:
            logger: A logger object to use for logging messages.
        """
        file_path = self._get_file_path()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(file_path, self.as_dict(), allow_pickle=True)
        if logger:
            logger.info(f"Autocalibration preprocessing parameters saved to: {file_path}")

    @classmethod
    def load(cls, logger: Optional[logging.Logger] = None) -> "PreprocessingParameters":
        """
        Load the preprocessing parameters from a file and return a
        PreprocessingParameters instance.

        Args:
            logger: A logger object to use for logging messages.

        Returns:
            PreprocessingParameters: An instance of PreprocessingParameters
                                     with loaded data, or a new instance if
                                     the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path()
        try:
            loaded_data = np.load(file_path, allow_pickle=True).item()
            log_msg = f"Preprocessing parameters loaded from: {file_path}"
            logger.info(log_msg) if logger else print(log_msg)
            return cls(**loaded_data)
        except FileNotFoundError:
            error_msg = (
                f"Preprocessing parameters file not found at {file_path}. Returning new instance."
            )
            logger.warning(error_msg) if logger else print(error_msg)
            return cls()
        except Exception as e:
            error_msg = f"Failed to load preprocessing parameters from {file_path}: {e}."
            logger.error(error_msg)
            raise Exception(error_msg)

    def fit(
        self,
        phase,
        embeddings: list[Embedding],
        flow_data: FlowData,
        config: PreprocessingConfig,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Select featuresfor the preprocessing based on the provided embeddings and separator data.

        Args:
            embeddings: List of Embedding objects containing the embedding data to use for updating.
            flow_data: FlowData object containing the flow data to use for updating.
            logger: A logger object to use for logging messages.
        """

        embeddings_array = np.squeeze(
            np.array([embedding.embedding_data for embedding in embeddings])
        )
        reference_array = np.squeeze(np.array([flow_data.flowrates]))

        scaler = StandardScaler()  # make one scaler; reuse if you want *global* scaling
        embeddings_array = scaler.fit_transform(embeddings_array)  # .ravel()   # 1-D back again

        self.feature_indices[phase] = []
        correlations = []
        for idx_in_embedding in range(embeddings_array.shape[1]):
            v1 = embeddings_array[:, idx_in_embedding]
            corr = get_corr(v1, reference_array)
            correlations.append([idx_in_embedding, corr])
        # select the data
        vector = sorted(correlations, key=lambda x: x[1], reverse=True)
        for id, _ in vector[: config.number_of_selected_features]:
            self.feature_indices[phase].append(id)


def preprocess_embeddings(
    phase, embedding: Embedding, preprocessing_parameters: PreprocessingParameters
) -> Embedding:
    """
    Preprocess the embedding data using the provided preprocessing parameters.

    Args:
        embedding: Embedding object containing the embedding data to preprocess.
        preprocessing_parameters: object containing the parameters for preprocessing.

    Returns:
        Embedding: A new Embedding object with preprocessed data.
    """
    preprocessed_data = embedding.embedding_data[preprocessing_parameters.feature_indices[phase]]
    return Embedding(timestamp=embedding.timestamp, embedding_data=preprocessed_data)
