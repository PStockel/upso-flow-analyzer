"""Module for Embedding and its utility functions."""

import logging
from os.path import join

import h5py
import numpy as np
from git import Repo

from flowanalyzer.data.file import DataFile
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


class Embedding:
    """
    Class representing an embedding.
    Embeddings are the output of the encoder and are used for training models.
    """

    timestamp: float
    embedding_data: np.ndarray
    scr_file: DataFile

    def __init__(self, embedding_data: np.ndarray, timestamp: float, scr_file: DataFile):
        """
        Initializes the embedding with a numpy array and a timestamp.

        Args:
            embedding_data (np.ndarray): The embedding data.
            timestamp (float): The timestamp associated with the embedding.
            scr_file (str): Source file of bscan data
        """

        self.embedding_data = embedding_data
        self.timestamp = timestamp
        self.scr_file = scr_file


def get_embeddings_in_time(
    embeddings: list[Embedding], start_time: int, end_time: int | None
) -> list[Embedding]:
    """
    Get the Embedding objects from a given time range. If end_time is None, it will return all
    Embeddings from the start_time to the end of the list.

    Args:
        embeddings (list[BScan]): List of Embedding objects.
        start_time (int): Start time in seconds.
        end_time (int | None): End time in seconds.
            If None, it will return all Embeddings from start_time to the end.

    Returns:
        list[Embedding]: List of Embedding objects within the specified time range.
    """
    if end_time:
        embedding_in_file = [
            embedding for embedding in embeddings if start_time <= embedding.timestamp < end_time
        ]
    else:
        embedding_in_file = [
            embedding for embedding in embeddings if start_time <= embedding.timestamp
        ]
    return embedding_in_file


def save_embeddings_to_hdf5(
    logger: logging.Logger,
    file_embeddings: list[Embedding],
    filename: str = "embeddings.hdf5",
    run_id: str = "default",
):
    """
    Save list of Embedding objects to an HDF5 file.

    Args:
        logger: Logger instance for warnings and infos
        file_embeddings: List of Embedding objects to save in file
        filename (str): Name of the output HDF5 file. Default is "embeddings.hdf5"
        run_id (str): ID of the Dagster run. Default is "default".
    """

    filepath = join(get_data_path(subdir=Dirnames.embedding), filename)

    with h5py.File(filepath, "w") as file:
        data_group_in_hdf5 = file.create_group("data")

        for embedding_idx, embedding in enumerate(file_embeddings):
            group_name = f"embedding_{embedding_idx:03d}"
            group = data_group_in_hdf5.create_group(group_name)
            group.attrs["timestamp"] = embedding.timestamp
            group.create_dataset("data", data=embedding.embedding_data)

        config_grp = file.create_group("config")

        commit_hash = Repo(".").head.commit.hexsha[:7]

        config_grp.create_dataset("commit_hash", data=commit_hash)
        config_grp.create_dataset("dagster_run_id", data=run_id)

    logger.info(f"Saving {len(file_embeddings)} Embedding objects to {filepath}")


def load_embeddings_from_file(embedding_file: DataFile) -> list[Embedding]:
    """
    Load embeddings from a file.

    Args:
        embedding_file: Path to the embedding file.

    Returns:
        list[Embedding]: List of Embedding objects loaded from the file.
    """

    embeddings = []

    with open(embedding_file.filepath, "rb") as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for group_name in data_group_in_hdf5.keys():
                group = data_group_in_hdf5[group_name]
                timestamp = group.attrs["timestamp"]
                embedding_data = group["data"][:]
                embeddings.append(
                    Embedding(
                        timestamp=timestamp, embedding_data=embedding_data, scr_file=embedding_file
                    )
                )

    return embeddings
