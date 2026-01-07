"""Module for Embedding and its utility functions."""

from dataclasses import dataclass
from logging import Logger
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.data import read_result_data_from_hdf5
from flowanalyzer.utils.filenames import Jobnames


@dataclass
class Feature:
    """
    Class representing a feature.
    Features are the output of the encoder and are used for training models.
    """

    timestamp: float
    feature_dict: dict[str, float | np.ndarray]

    def __init__(
        self,
        timestamp: float,
        feature_dict: dict[str, float | np.ndarray],
    ):
        """
        Initializes the embedding with a numpy array and a timestamp.

        Args:
            feature_dict (dict[str, float|np.ndarray]): The feature data.
            timestamp (float): The timestamp associated with the feature.
        """

        self.feature_dict = feature_dict
        self.timestamp = timestamp


def get_features_in_time(
    features: list[Feature], start_time: int, end_time: int | None
) -> list[Feature]:
    """
    Get the Feature objects from a given time range. If end_time is None, it will return all
    Features from the start_time to the end of the list.

    Args:
        features (list[Feature]): List of Feature objects.
        start_time (int): Start time in seconds.
        end_time (int | None): End time in seconds.
            If None, it will return all Features from start_time to the end.

    Returns:
        list[Feature]: List of Feature objects within the specified time range.
    """
    if end_time:
        features_in_file = [
            feature for feature in features if start_time <= feature.timestamp < end_time
        ]
    else:
        features_in_file = [feature for feature in features if start_time <= feature.timestamp]
    return features_in_file


def load_features_for_embedding_file(
    embedding_file: DataFile,
    feature_selection: list[str],
    data_storage: DataStorage,
    logger: Logger | None = None,
) -> list[Feature]:
    """
    Load features from a file. The feature files can be stored either in the provided data_storage
    (datahandler input storage) or in the storage of the embedding file (datahandler
    emulation output storage).

    Args:
        embedding_file (DataFile): The DataFile object representing the feature file to load.
        feature_selection (list[str]): List of feature keys to select from the results.
        data_storage (DataStorage): The Datahandler DataStorage instance to read the feature file
            from. The feature files can be stored either in this DataStorage or in the output
            storage of the embedding file.
        logger (Logger, optional): Logger for logging messages. Defaults to None.

    Returns:
        list[Feature]: List of Feature objects loaded from the file.
    """
    if data_storage.exists(embedding_file.filename):
        feature_file = DataFile(
            filepath=Path(*[embedding_file.filename]),
            storage=data_storage,
        )
    else:
        if logger:
            logger.info(
                f"Datahandler feature files not found in '{data_storage.base_path}'. "
                f"Searching for emulated feature files in output storage "
                f"'{embedding_file.storage.base_path}' instead."
            )
        # get emulated feature file
        feature_file = DataFile(
            filepath=Path(*[Jobnames.datahandler_emulation, embedding_file.filename]),
            storage=embedding_file.storage,
        )

    features = []

    result_data = read_result_data_from_hdf5(result_file=feature_file)

    for result in result_data:
        features.append(
            Feature(
                timestamp=result.timestamp,
                feature_dict={
                    key: value for key, value in result.results.items() if key in feature_selection
                },
            )
        )

    return features


def add_features_to_embeddings(
    embeddings_in_file: list[Embedding],
    embedding_file: DataFile,
    data_storage: DataStorage,
    feature_selection: list[str],
    logger: Logger | None = None,
) -> list[Embedding]:
    """Add features from a feature file to the corresponding embeddings.
    Args:
        embeddings_in_file (list[Embedding]): List of Embedding objects.
        embedding_file (DataFile): The DataFile object containing the embeddings.
        data_storage (DataStorage): The DataStorage instance to read the feature file.
        feature_selection (list[str]): List of feature keys to select from the results.
        logger (Logger, optional): Logger for logging messages. Defaults to None.
    Returns:
        list[Embedding]: List of Embedding objects with added features.
    """
    features_in_file: list[Feature] = load_features_for_embedding_file(
        embedding_file=embedding_file,
        feature_selection=feature_selection,
        data_storage=data_storage,
        logger=logger,
    )

    feature_timestamps = np.array([feature.timestamp for feature in features_in_file])
    feature_array = np.array([list(feature.feature_dict.values()) for feature in features_in_file])

    embedding_timestamps = np.array([embedding.timestamp for embedding in embeddings_in_file])
    interpolation_function = interp1d(
        feature_timestamps, feature_array, axis=0, bounds_error=False, fill_value="extrapolate"
    )
    feature_array_interpolated = interpolation_function(embedding_timestamps)

    embeddings_extended = []
    for embedding in embeddings_in_file:
        embedding_array = np.concatenate(
            [
                embedding.embedding_data.reshape(-1),
                feature_array_interpolated[
                    np.where(embedding_timestamps == embedding.timestamp)[0][0]
                ].reshape(-1),
            ],
            axis=0,
        )
        embedding_extended = Embedding(
            embedding_data=embedding_array,
            timestamp=embedding.timestamp,
            source_file=embedding.source_file,
            temperature=embedding.temperature,
        )
        embeddings_extended.append(embedding_extended)
    return embeddings_extended
