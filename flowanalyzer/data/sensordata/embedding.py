"""Module for Embedding and its utility functions."""

import subprocess
from os.path import join

import h5py
import numpy as np

from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


class Embedding:
    """
    Class representing an embedding.
    Embeddings are the output of the encoder and are used for training models.
    """

    timestamp: float
    embedding: np.ndarray

    def __init__(self, embedding: np.ndarray, timestamp: float):
        """
        Initializes the embedding with a numpy array and a timestamp.

        Args:
            embedding (np.ndarray): The embedding data.
            timestamp (float): The timestamp associated with the embedding.
        """
        self.embedding = embedding
        self.timestamp = timestamp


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
    context, embeddings: list[Embedding], filename: str = "embeddings.hdf5"
):
    """
    Save list of Embedding objects to an HDF5 file.
    Args:
        context: The context for logging and file handling.
        embeddings (list[Embedding]): List of Embedding objects to save.
        filename (str): Name of the output HDF5 file. Default is "embeddings.hdf5".
    """
    filepath = join(get_data_path(subdir=Dirnames.embedding), filename)
    with h5py.File(filepath, "w") as file:
        data_group_in_hdf5 = file.create_group("data")
        for i, embedding in enumerate(embeddings):
            group_name = f"embedding_{i:03d}"
            group = data_group_in_hdf5.create_group(group_name)
            group.attrs["timestamp"] = embedding.timestamp
            group.create_dataset("data", data=embedding.embedding)

        config_grp = file.create_group("config")
        commit_hash = (
            subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode("ascii").strip()
        )
        config_grp.create_dataset("git_commit_hash", data=commit_hash)
        config_grp.create_dataset("dagster_run_id", data=context.run_id)

    context.log.info(f"Saving {len(embeddings)} Embedding objects to {filepath}")
