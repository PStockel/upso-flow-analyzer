"""Module for Embedding and its utility functions."""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from git import Repo

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.model.versionedmodel import VersionedModel
from flowanalyzer.utils.filenames import Dirnames


@dataclass
class Embedding:
    """
    Class representing an embedding.
    Embeddings are the output of the encoder and are used for training models.
    """

    timestamp: float
    embedding_data: np.ndarray
    source_file: DataFile
    temperature: float | None = None

    def __init__(
        self,
        embedding_data: np.ndarray,
        timestamp: float,
        source_file: DataFile = None,
        temperature: float | None = None,
    ):
        """
        Initializes the embedding with a numpy array and a timestamp.

        Args:
            embedding_data (np.ndarray): The embedding data.
            timestamp (float): The timestamp associated with the embedding.
            source_file (DataFile, optional): Source file from which the embedding was loaded.
            temperature (Optional[float], optional): Temperature associated with the embedding.
        """

        self.embedding_data = embedding_data
        self.timestamp = timestamp
        self.source_file = source_file
        self.temperature = temperature

    def to_dict(self) -> dict:
        """Convert the Embedding instance to a dictionary."""
        return {
            "timestamp": self.timestamp,
            "filepath": str(self.source_file.filepath) if self.source_file else None,
            "storage_base_path": str(self.source_file.storage.base_path)
            if self.source_file
            else None,
            "filename": self.source_file.filename if self.source_file else None,
            "temperature": self.temperature,
        }


def get_embeddings_in_time(
    embeddings: list[Embedding],
    start_time: int,
    end_time: int | None,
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


def save_embeddings_to_hdf5(  # noqa: PLR0913
    data_storage: DataStorage,
    file_embeddings: list[Embedding],
    filename: str,
    logger: logging.Logger,
    run_id: str = "",
    job_name: str = "",
    embedding_model: VersionedModel = None,
    postprocessed: bool = True,
):
    """
    Save list of Embedding objects to an HDF5 file.

    Args:
        data_storage: DataStorage instance to save the file.
        file_embeddings: List of Embedding objects to save in file
        filename (str): Name of the output HDF5 file.
        logger: Logger instance for warnings and infos
        run_id (str): ID of the Dagster run.
        job_name (str): Name of the Dagster job to store the embeddings in.
        embedding_model (AbstractFingerprintModel): Embedding model used to generate the embeddings.
        postprocessed (bool): Whether the embeddings are postprocessed or not.
    """

    if postprocessed:
        filepath = Path(*[job_name, Dirnames.embedding_postprocessed, filename])
    else:
        filepath = Path(*[job_name, Dirnames.embedding, filename])

    with data_storage.open_write_stream(filepath) as file:
        with h5py.File(file, "w") as h5file:
            data_group_in_hdf5 = h5file.create_group("data")

            for embedding_idx, embedding in enumerate(file_embeddings):
                group_name = f"embedding_{embedding_idx:03d}"
                group = data_group_in_hdf5.create_group(group_name)
                group.attrs["timestamp"] = embedding.timestamp
                group.create_dataset("data", data=embedding.embedding_data, compression="gzip")

                if embedding.temperature is not None:
                    group.attrs["temperature"] = embedding.temperature

            config_grp = h5file.create_group("config")

            image_name = os.getenv("DAGSTER_CURRENT_IMAGE", None)
            config_grp.create_dataset(
                "code_version",
                data=image_name if image_name else Repo(".").head.commit.hexsha[:7],
            )
            config_grp.create_dataset("dagster_run_id", data=run_id)
            mlflow_fitting_run_id = embedding_model.run_id if embedding_model else "unknown"
            config_grp.create_dataset("fingerprint_fitting_mlflow_run", data=mlflow_fitting_run_id)
            fingerprint_model_name = (
                embedding_model.registered_name if embedding_model else "unknown"
            )
            config_grp.create_dataset("fingerprint_model_name", data=fingerprint_model_name)

    logger.info(f"Saving {len(file_embeddings)} Embedding objects to {filepath}")


def load_embeddings_from_file(
    embedding_file: DataFile,
) -> list[Embedding]:
    """
    Load embeddings from a file.

    Args:
        data_storage: DataStorage instance to read the file.
        embedding_file: Path to the embedding file.

    Returns:
        list[Embedding]: List of Embedding objects loaded from the file.
    """

    embeddings = []

    with embedding_file.get() as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for group_name in data_group_in_hdf5.keys():
                group = data_group_in_hdf5[group_name]
                timestamp = group.attrs["timestamp"]
                embedding_data = group["data"][:]
                embeddings.append(
                    Embedding(
                        timestamp=timestamp,
                        embedding_data=embedding_data,
                        source_file=embedding_file,
                        temperature=group.attrs.get("temperature", None),
                    ),
                )
    return embeddings


def load_embeddings_from_file_with_model_info(
    data_storage: DataStorage,
    embedding_file: DataFile,
    logger: logging.Logger | None = None,
) -> tuple[list[Embedding], dict]:
    """
    Load embeddings from a file and retrieve embedding model information.

    Args:
        data_storage: DataStorage instance to read the file.
        embedding_file: Path to the embedding file.
        logger: Logger instance for warnings and infos

    Returns:
        list[Embedding]: List of Embedding objects loaded from the file.
        dict: Dictionary containing embedding model information:
            model_name: Name of the embedding model used to generate the embeddings.
            run_id: MLflow run ID of the embedding model used to generate the embeddings.
    """

    embeddings = []

    with data_storage.get(embedding_file.filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for group_name in data_group_in_hdf5.keys():
                group = data_group_in_hdf5[group_name]
                timestamp = group.attrs["timestamp"]
                embedding_data = group["data"][:]
                temperature = group.attrs.get("temperature", None)
                embeddings.append(
                    Embedding(
                        timestamp=timestamp,
                        embedding_data=embedding_data,
                        source_file=embedding_file,
                        temperature=temperature,
                    ),
                )
            config_group = hdf5_file.get("config", None)
            if (
                "fingerprint_fitting_mlflow_run" in config_group.keys()
                and "fingerprint_model_name" in config_group.keys()
            ):
                embedding_model_run_id = config_group.get("fingerprint_fitting_mlflow_run").asstr()[
                    ()
                ]
                embedding_model_name = config_group.get("fingerprint_model_name").asstr()[()]
                embedding_model_dict = {
                    "model_name": embedding_model_name,
                    "run_id": embedding_model_run_id,
                }
            else:
                embedding_model_dict = {"model_name": "unknown", "run_id": "unknown"}
                if logger:
                    logger.warning(
                        f"Embedding model information not found in {embedding_file.filepath}. "
                        f"Returning empty dictionary.",
                    )
    return embeddings, embedding_model_dict
