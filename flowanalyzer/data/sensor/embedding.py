"""Module for Embedding and its utility functions."""

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from git import Repo

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.file import EmatSensorDataFile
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

    source_file: DataFile | None = None
    embedding_data_len: int | None = None
    temperature: float | None = None
    add_temperature_to_embedding: bool = False
    feature_data: np.ndarray | None = None
    feature_data_len: int | None = None
    hist_bins: int | None = None
    histogram_data: np.ndarray | None = None
    histogram_data_len: int | None = None
    preprocessed: bool = False

    def __init__(
        self,
        embedding_data: np.ndarray,
        timestamp: float,
        source_file: DataFile | None = None,
        temperature: float | None = None,
        feature_data: np.ndarray | None = None,
        add_temperature_to_embedding: bool = False,
        histogram_data: np.ndarray | None = None,
        hist_bins: int | None = None,
        preprocessed: bool = False,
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
        self.embedding_data_len = len(embedding_data)
        self.timestamp = timestamp
        self.source_file = source_file
        self.temperature = temperature
        self.feature_data = feature_data
        self.feature_data_len = len(feature_data) if feature_data is not None else None
        self.add_temperature_to_embedding = add_temperature_to_embedding
        self.hist_bins = hist_bins
        self.histogram_data = histogram_data
        self.histogram_data_len = len(histogram_data) if histogram_data is not None else None
        self.preprocessed = preprocessed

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
            "preprocessed": self.preprocessed,
            "embedding_data_len": self.embedding_data_len,
            "feature_data_len": self.feature_data_len,
            "histogram_data_len": self.histogram_data_len,
            "hist_bins": self.hist_bins,
        }

    def get_combined_embedding(self) -> np.ndarray:
        """
        Get the combined embedding data, which includes the original embedding data and the features
        if they are included in the embedding.

        Returns:
            np.ndarray: The combined embedding data.
        """

        embedding_data = self.embedding_data.reshape(-1)
        if self.preprocessed:
            return embedding_data
        if self.feature_data is not None:
            embedding_data = np.concatenate([embedding_data, self.feature_data.reshape(-1)])
        if self.add_temperature_to_embedding and self.temperature is not None:
            embedding_data = np.concatenate([embedding_data, np.array([self.temperature])])
        if self.histogram_data is not None:
            embedding_data = np.concatenate([embedding_data, self.histogram_data.reshape(-1)])
        return embedding_data

    def set_preprocessed_embedding(self, data: np.ndarray) -> "Embedding":
        """
        Set the embedding data from a preprocessed embedding array. After preprocessing, we clean
        the embedding data and only keep the embedding dimensions, while the features and histogram
        features are set to None. The length variable are kept.

        Emb
        Args:
            data (np.ndarray): The preprocessed embedding data to set.
        Returns:
            Embedding: The updated Embedding instance with the new embedding data.
        """
        self.embedding_data = data
        self.histogram_data = None
        self.feature_data = None
        self.preprocessed = True

        return self

    def add_features_to_embedding(self, features: np.ndarray) -> "Embedding":
        """
        Add features to the embedding data.

        Args:
            features (np.ndarray): The features to add to the embedding.

        Returns:
            Embedding: The updated Embedding instance with the new embedding data.
        """
        if self.embedding_data is None:
            raise ValueError("Embedding data is None. Cannot add features.")
        self.feature_data = features.reshape(-1)
        self.feature_data_len = len(self.feature_data)
        return self

    def set_combined_embedding(
        self,
        data: np.ndarray,
        source_file: DataFile | None = None,
        temperature: float | None = None,
        timestamp: float | None = None,
    ) -> "Embedding":
        """
        Set the embedding data from a combined embedding array, which includes the original
        embedding data, the features, and the temperature.

        Args:
            data (np.ndarray): The combined embedding data to set.
            source_file (DataFile, optional): Source file from which the embedding was loaded.
            temperature (float, optional): Temperature associated with the embedding.
            timestamp (float, optional): Timestamp associated with the embedding.
        Returns:
            Embedding: The updated Embedding instance with the new embedding data.
        """

        if timestamp is not None:
            self.timestamp = timestamp
        if source_file is not None:
            self.source_file = source_file
        if temperature is not None:
            self.temperature = temperature

        embedding_data = data
        if not self.preprocessed:
            if self.histogram_data is not None and self.hist_bins is not None:
                self.histogram_data = embedding_data[: self.histogram_data_len]
                embedding_data = embedding_data[: -self.histogram_data_len]
            if self.add_temperature_to_embedding and self.temperature is not None:
                self.temperature = embedding_data[-1]
                embedding_data = embedding_data[:-1]
            if self.feature_data is not None:
                self.feature_data = embedding_data[-self.feature_data_len :]
                embedding_data = embedding_data[: -self.feature_data_len]

        self.embedding_data = embedding_data
        return self

    def add_histogram_to_embedding(self, hist_features: np.ndarray, hist_bins: int) -> np.ndarray:
        """
        Add histogram features to the embedding data.

        Args:
            hist_features (np.ndarray): The histogram features to add to the embedding.
            hist_bins (int): The number of bins used for the histogram, which determines the length
                of the histogram features.

        Returns:
            np.ndarray: The combined embedding data with the histogram features added.
        """
        if self.embedding_data is None:
            raise ValueError("Embedding data is None. Cannot add histogram features.")
        if hist_features.shape[0] != hist_bins * self.get_combined_embedding().shape[0]:
            raise ValueError(
                f"Length of histogram features ({hist_features.shape[0]}) does not match expected "
                f"length ({hist_bins * self.get_combined_embedding().shape[0]}). Cannot add "
                f"histogram features to embedding."
            )
        self.histogram_data = hist_features
        self.hist_bins = hist_bins
        self.histogram_data_len = len(hist_features)

    def get_embedding_masks(self):
        """Get masks for the embedding data, features, temperature, and histogram features.
        Returns:
            dict: A dictionary containing the masks for the embedding data, features, temperature,
            and histogram features.
        """

        embedding_masks = np.zeros_like(self.get_combined_embedding(), dtype=bool)
        embedding_masks[: self.embedding_data_len] = True
        feature_data_mask = np.zeros_like(self.get_combined_embedding(), dtype=bool)
        if self.feature_data is not None:
            feature_data_mask[
                self.embedding_data_len : self.embedding_data_len + self.feature_data_len
            ] = True
        temperature_mask = np.zeros_like(self.get_combined_embedding(), dtype=bool)
        if self.add_temperature_to_embedding and self.temperature is not None:
            temperature_mask[
                self.embedding_data_len + self.feature_data_len : self.embedding_data_len
                + self.feature_data_len
                + self.temperature_len
            ] = True
        histogram_data_mask = np.zeros_like(self.get_combined_embedding(), dtype=bool)
        if self.histogram_data is not None:
            histogram_data_mask[
                self.embedding_data_len
                + self.feature_data_len
                + self.temperature_len : self.embedding_data_len
                + self.feature_data_len
                + self.temperature_len
                + self.histogram_data_len
            ] = True

        masks = {
            "embedding_data_mask": embedding_masks,
            "feature_data_mask": feature_data_mask,
            "temperature_mask": temperature_mask,
            "histogram_data_mask": histogram_data_mask,
        }
        return masks


def distribute_combined_embedding_to_components(
    combined_embedding_data: np.ndarray, masks: dict[str, np.ndarray]
) -> Embedding:
    """Distribute the combined embedding data back to the original embedding components
    (embedding data, features, temperature, and histogram features) based on the provided masks.

    Args:
    combined_embedding_data (np.ndarray): The combined embedding data.
    masks (dict[str, np.ndarray]): A dictionary containing the masks for the embedding data,
        features, temperature, and histogram features.
    Returns:
        embedding_data (np.ndarray): The original embedding data extracted from the combined
            embedding.
        feature_data (np.ndarray | None): The features extracted from the combined embedding,
            or None if not included.
        temperature (float | None): The temperature extracted from the combined embedding,
            or None if not included.
        histogram_data (np.ndarray | None): The histogram features extracted from the
            combined embedding, or None if not included.
    """
    embedding_data = combined_embedding_data[masks["embedding_data_mask"]]

    feature_data = (
        combined_embedding_data[masks["feature_data_mask"]]
        if "feature_data_mask" in masks
        else None
    )
    feature_data = feature_data if feature_data is not None and len(feature_data) > 0 else None

    temperature = (
        combined_embedding_data[masks["temperature_mask"]] if "temperature_mask" in masks else None
    )
    temperature = temperature if temperature is not None else None

    histogram_data = (
        combined_embedding_data[masks["histogram_data_mask"]]
        if "histogram_data_mask" in masks
        else None
    )
    histogram_data = (
        histogram_data if histogram_data is not None and len(histogram_data) > 0 else None
    )
    return embedding_data, feature_data, temperature, histogram_data


def get_embeddings_in_time(
    embeddings: list[Embedding],
    start_time: int | None,
    end_time: int | None,
) -> list[Embedding]:
    """
    Get the Embedding objects from a given time range. If end_time is None, it will return all
    Embeddings from the start_time to the end of the list.

    Args:
        embeddings (list[Embedding]): List of Embedding objects.
        start_time (int | None): Start time in seconds.
            If None, it will return all Embeddings from the beginning of the list to the end_time.
        end_time (int | None): End time in seconds.
            If None, it will return all Embeddings from start_time to the end.

    Returns:
        list[Embedding]: List of Embedding objects within the specified time range.
    """
    if end_time and start_time and end_time < start_time:
        embedding_in_file = [
            embedding for embedding in embeddings if start_time <= embedding.timestamp < end_time
        ]
    elif end_time is None and start_time:
        embedding_in_file = [
            embedding for embedding in embeddings if start_time <= embedding.timestamp
        ]
    elif end_time is not None and start_time is None:
        embedding_in_file = [
            embedding for embedding in embeddings if embedding.timestamp < end_time
        ]
    else:
        embedding_in_file = embeddings
    return embedding_in_file


def save_embeddings_to_hdf5(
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
    embedding_file: EmatSensorDataFile,
    logger: logging.Logger | None = None,
) -> list[Embedding]:
    """
    Load embeddings from a file.

    Args:
        embedding_file: Path to the embedding file.
        logger: Logger instance for warnings and infos

    Returns:
        list[Embedding]: List of Embedding objects loaded from the file.
    """

    embeddings = []

    with embedding_file.open_hdf5() as hdf5_file:
        data_group_in_hdf5 = hdf5_file["data"]
        for group_name in data_group_in_hdf5.keys():
            group = data_group_in_hdf5[group_name]
            timestamp = group.attrs["timestamp"]
            embedding_data: np.ndarray = group["data"][:]
            embeddings.append(
                Embedding(
                    timestamp=timestamp,
                    embedding_data=embedding_data.reshape(-1),
                    source_file=embedding_file,
                    temperature=group.attrs.get("temperature", None),
                ),
            )
    return embeddings


def load_model_info_from_file(
    embedding_file: EmatSensorDataFile,
    logger: logging.Logger | None = None,
) -> dict:
    """
    Load retrieve embedding model information from an embedding file.

    Args:
        embedding_file: EmatSensorDataFile object representing the embedding file.
        logger: Logger instance for warnings and infos

    Returns:
        dict: Dictionary containing embedding model information:
            model_name: Name of the embedding model used to generate the embeddings.
            run_id: MLflow run ID of the embedding model used to generate the embeddings.
    """

    with embedding_file.open_hdf5() as hdf5_file:
        config_group = hdf5_file.get("config", None)
        if (
            "fingerprint_fitting_mlflow_run" in config_group.keys()
            and "fingerprint_model_name" in config_group.keys()
        ):
            embedding_model_run_id = config_group.get("fingerprint_fitting_mlflow_run").asstr()[()]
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
    return embedding_model_dict
