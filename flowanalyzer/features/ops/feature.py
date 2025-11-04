"""Module for Embedding and its utility functions."""

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
from git import Repo

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Jobnames


@dataclass
class Feature:
    """
    Class representing a feature.
    Features are the output of the encoder and are used for training models.
    """

    timestamp: float
    direct_signal_features: dict[str, np.ndarray]
    doppler_features: dict[str, np.ndarray]

    def __init__(
        self,
        timestamp: float,
        direct_signal_features: dict[str, np.ndarray],
        doppler_features: dict[str, np.ndarray] | None = None,
    ):
        """
        Initializes the embedding with a numpy array and a timestamp.

        Args:
            embedding_data (np.ndarray): The embedding data.
            timestamp (float): The timestamp assoc  iated with the embedding.
            scr_file (str): Source file of bscan data
        """

        self.direct_signal_features = direct_signal_features
        self.doppler_features = doppler_features
        self.timestamp = timestamp

    def to_dict(self) -> dict:
        """Convert the Embedding instance to a dictionary."""
        return {
            "timestamp": self.timestamp,
            "storage_base_path": str(self.source_file.storage.base_path)
            if self.source_file
            else None,
            "filename": self.source_file.filename if self.source_file else None,
        }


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


def save_features_to_hdf5(  # noqa: PLR0913
    data_storage: DataStorage,
    file_features: list[Feature],
    filename: str,
    logger: logging.Logger,
    run_id: str = "",
    job_name: str = "",
):
    """
    Save list of Feature objects to an HDF5 file.

    Args:
        data_storage: DataStorage instance to save the file.
        file_features: List of Feature objects to save in file
        filename (str): Name of the output HDF5 file.
        logger: Logger instance for warnings and infos
        run_id (str): ID of the Dagster run.
        job_name (str): Name of the Dagster job to store the features in.
    """

    filepath = Path(*[job_name, filename])

    with data_storage.open_write_stream(filepath) as file:
        with h5py.File(file, "w") as h5file:
            data_group_in_hdf5 = h5file.create_group("data")

            for feature_idx, feature in enumerate(file_features):
                group_name = f"feature_{feature_idx:03d}"
                group = data_group_in_hdf5.create_group(group_name)
                group.attrs["timestamp"] = feature.timestamp
                direct_signal_features = group.create_group("direct_signal_features")
                for key, value in feature.direct_signal_features.items():
                    direct_signal_features.create_dataset(key, data=value)
                doppler_features = group.create_group("doppler_features")
                for key, value in feature.doppler_features.items():
                    doppler_features.create_dataset(key, data=value)

            config_grp = h5file.create_group("config")

            image_name = os.getenv("DAGSTER_CURRENT_IMAGE", None)
            config_grp.create_dataset(
                "code_version", data=image_name if image_name else Repo(".").head.commit.hexsha[:7]
            )
            config_grp.create_dataset("dagster_run_id", data=run_id)

    logger.info(f"Saving {len(file_features)} Feature objects to {filepath}")


def generate_feature_filename(sensor_file: DataFile, timestamp: float) -> str:
    """
    Generate a filename for the feature file based on the sensor file and timestamp.

    Args:
        sensor_file (DataFile): The source sensor file.
        timestamp (float): The timestamp associated with the feature.

    Returns:
        str: Generated filename for the feature file.
    """
    base_name = Path(sensor_file.filename).stem[:-20]
    timestamp_str = datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S")
    feature_filename = f"{base_name}_{timestamp_str}.hdf5"
    return feature_filename


def load_features_from_file(data_storage: DataStorage, feature_file: DataFile) -> list[Feature]:
    """
    Load features from a file.

    Args:
        data_storage: DataStorage instance to read the file.
        feature_file: Path to the feature file.

    Returns:
        list[Feature]: List of Feature objects loaded from the file.
    """

    features = []

    with data_storage.get(feature_file.filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for group_name in data_group_in_hdf5.keys():
                group = data_group_in_hdf5[group_name]
                timestamp = group.attrs["timestamp"]

                doppler_grp = group["doppler_features"]
                doppler_data = {key: doppler_grp[key][()] for key in doppler_grp.keys()}
                direct_signal_grp = group["direct_signal_features"]
                feature_data = {key: direct_signal_grp[key][()] for key in direct_signal_grp.keys()}

                features.append(
                    Feature(
                        timestamp=timestamp,
                        direct_signal_features=feature_data,
                        doppler_features=doppler_data,
                    )
                )

    return features


def add_features_to_embeddings(
    embeddings_in_file: list[Embedding], embedding_file: DataFile, data_storage: DataStorage
) -> list[Embedding]:
    """Add features from a feature file to the corresponding embeddings.
    Args:
        embeddings_in_file (list[Embedding]): List of Embedding objects.
        embedding_file (DataFile): The DataFile object containing the embeddings.
        data_storage (DataStorage): The DataStorage instance to read the feature file.
    Returns:
        list[Embedding]: List of Embedding objects with added features.
    """
    feature_file = DataFile(
        filepath=Path(*[Jobnames.feature_extraction, embedding_file.filename]),
        storage=data_storage,
    )
    features_in_file = load_features_from_file(data_storage=data_storage, feature_file=feature_file)

    embeddings_timestamps = np.array([emb.timestamp for emb in embeddings_in_file])
    embeddings_extended = []
    for feature_in_file in features_in_file:
        matching_embedding = embeddings_in_file[
            np.argwhere(np.abs(embeddings_timestamps - feature_in_file.timestamp) < 1)[0][0]
        ]

        feature_vectorized = np.concatenate(
            (
                np.array(list(feature_in_file.direct_signal_features.values())).flatten(),
                np.array(list(feature_in_file.doppler_features.values())).flatten(),
            )
        )
        embedding_extended = Embedding(
            embedding_data=np.concatenate(
                (
                    np.array(matching_embedding.embedding_data).flatten(),
                    feature_vectorized,
                )
            ),
            timestamp=feature_in_file.timestamp,
            source_file=matching_embedding.source_file,
        )
        embeddings_extended.append(embedding_extended)
    return embeddings_extended
