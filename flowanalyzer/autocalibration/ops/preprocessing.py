"""This module contains the PreprocessingParameters class and related functions used for
preprocessing the embeddings before applying the autocalibration model.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.preprocessing import StandardScaler

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.arrayutils import calculate_correlation
from flowanalyzer.utils.filenames import Dirnames, Filenames


class EmbeddingPreprocessionParameters:
    """
    Class handling the preproccesing of fingerprint embeddings in the
    autocalibration model. The PreprocessionParameters class supports
    different parameters for the different flow phases.
    """

    feature_indices: dict[str, list[int]]

    def __init__(self, feature_indices: Optional[dict[str, list[int]]] = None):
        """
        Initialize the Autocalibration EmbeddingPreprocessionParameters instance.

        Args:
            feature_indices: indexes of features to extract.
        """
        self.feature_indices = feature_indices if feature_indices is not None else {}

    @classmethod
    def get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.
        preprocessing_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the preprocessing parameters.
        """
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.preprocessing_parameters,
            ]
        )

    def as_dict(self) -> dict[str, dict[str, list[int]]]:
        """
        Convert the EmbeddingPreprocessionParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the preprocessing parameters.
        """
        return {
            "feature_indices": self.feature_indices,
        }

    def update(
        self,
        phase: str,
        embeddings: list[Embedding],
        flow_data_list: list[FlowData],
        number_of_selected_features: int,
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the preprocessing parameters for the considered phase based on the provided embeddings.
        This method calculates the correlation between each feature in the embeddings and the
        flow data and selects the top features based on the specified number of selected features.

        Args:
            phase: Phase for which the preprocessing parameters are being fitted.
            embeddings: List of Embedding objects containing the embedding data to use for updating.
            flow_data_list: List of FlowData objects containing the flow data to use for updating.
            number_of_selected_features: Number of features to select based on correlation.
        """

        embeddings_array = np.squeeze(
            np.array([embedding.embedding_data for embedding in embeddings])
        )
        reference_array = np.array([flow_data.flowrate for flow_data in flow_data_list])

        scaler = StandardScaler()  # make one scaler; reuse if you want *global* scaling
        embeddings_array = scaler.fit_transform(embeddings_array)  # .ravel()   # 1-D back again

        # TODO: this resets the parameters. is this intended?
        # as the function is called 'fit', it is expected to update the parameters,
        # not to reset them. Maybe add a flag or don't reset them?
        self.feature_indices[phase] = []
        correlations = []
        for idx_in_embedding in range(embeddings_array.shape[1]):
            v1 = embeddings_array[:, idx_in_embedding]
            corr = calculate_correlation(v1, reference_array)
            correlations.append([idx_in_embedding, corr])
        # select the data
        vector = sorted(correlations, key=lambda x: x[1], reverse=True)
        for id, _ in vector[:number_of_selected_features]:
            self.feature_indices[phase].append(id)

    def reset(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Reset the preprocessing parameters by saving a new, default instance in the file.

        Args:
            data_storage: The data storage backend to use for saving the parameters.
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """
        self.__init__()
        self.save(data_storage=data_storage, subdir=subdir, logger=logger)
        log_msg = f"Preprocessing parameters reset to default values: {self.as_dict()}"
        logger.info(log_msg) if logger else print(log_msg)


def preprocess_embeddings(
    phase: str, embedding: Embedding, preprocessing_parameters: EmbeddingPreprocessionParameters
) -> Embedding:
    """
    Preprocess the embedding data using the provided preprocessing parameters.

    Args:
        phase: Phase for which the preprocessing is being done.
        embedding: Embedding object containing the embedding data to preprocess.
        preprocessing_parameters: object containing the parameters for preprocessing.

    Returns:
        Embedding: A new Embedding object with preprocessed data.
    """
    preprocessed_data = embedding.embedding_data[preprocessing_parameters.feature_indices[phase]]
    return Embedding(
        timestamp=embedding.timestamp,
        embedding_data=preprocessed_data,
        source_file=embedding.source_file,
    )
