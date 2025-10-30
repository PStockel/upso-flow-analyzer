"""Functions and classes for outlier detection in autocalibration."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Filenames


class OutlierDetection:
    """
    Class to for outlier detection in autocalibration.
    """

    model: LocalOutlierFactor | None
    n_neighbors: int

    def __init__(self, model: LocalOutlierFactor | None = None, n_neighbors: int = 20):
        """
        Initialize the OutlierDetection instance.

        Args:
            model: Outlier detection model.
        """
        self.model = model
        self.n_neighbors = 20  # Default number of neighbors for LOF

    @classmethod
    def _get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as
                subdir/Dirnames.autocalibration_parameters/Filenames.outlier_detection_model.

        Args:
            subdir: Subdirectory where the model should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the outlier detection model.
        """
        return Path(
            *[subdir, Dirnames.autocalibration_parameters, Filenames.outlier_detection_model]
        )

    def as_dict(self) -> dict:
        """
        Convert the OutlierDetection instance to a dictionary.

        Returns:
            dict: Dictionary representation of the outlier detection model.
        """
        return {
            "model": self.model,
            "n_neighbors": self.n_neighbors,
        }

    def save(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Save the outlier detection model to a file.
        Output path is defined as
                    subdir/Dirnames.autocalibration_parameters/Filenames.outlier_detection_model.

        Args:
            data_storage: The data storage backend to use for saving the model.
            subdir: Subdirectory where the model should be saved.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """

        file_path = self._get_file_path(subdir)
        with data_storage.open_write_stream(file_path) as file:
            np.save(file, self.as_dict(), allow_pickle=True)
        if logger:
            logger.info(f"Outlier detection model saved to: {file_path}")

    @classmethod
    def load(
        cls,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ) -> "OutlierDetection":
        """
        Load the outlier detection model from a file and return a
        OutlierDetection instance.

        Args:
            data_storage: The data storage backend to use for loading the model.
            subdir: Subdirectory where the model should be loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.

        Returns:
            OutlierDetection: An instance of OutlierDetection with loaded model.
        """
        file_path = cls._get_file_path(subdir)
        try:
            with data_storage.get(file_path) as data:
                loaded_data = np.load(data, allow_pickle=True).item()

            log_msg = f"Outlier detection model loaded from: {file_path}"
            logger.info(log_msg) if logger else print(log_msg)
            return cls(**loaded_data)
        except FileNotFoundError:
            error_msg = (
                f"Outlier detection model file not found at {file_path}. Returning new instance."
            )
            logger.warning(error_msg) if logger else print(error_msg)
            return cls()
        except Exception as e:
            error_msg = f"Failed to load outlier detection model from {file_path}: {e}."
            logger.error(error_msg)
            raise Exception(error_msg)

    def fit(
        self,
        embeddings: list[Embedding],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Fit the outlier detection model for the considered phase based on the provided embeddings.

        Args:
            embeddings: List of Embedding objects containing the embedding data used for fitting.
            logger: A logger object to use for logging messages.
        """
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])

        self.model = LocalOutlierFactor(
            novelty=True, n_neighbors=self.n_neighbors, contamination="auto"
        )
        self.model.fit(embedding_array.reshape(len(embeddings), -1))

    def detect_outliers(
        self,
        embeddings: list[Embedding],
        logger: Optional[logging.Logger] = None,
    ) -> list[float]:
        """
        Detects outliers in the provided embeddings using the specified outlier detection model.

        Args:
            embeddings: List of embeddings to reduce.
            logger: A logger object to use for logging messages. Optional defaults to None.

        Returns:
            list[float]: List of boolean values indicating the presence of outliers
                        (-1: outlier, 1: inlier).
        """
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
        outlier_labels = (
            self.model.predict(embedding_array.reshape(len(embeddings), -1))
            .astype(np.float16)
            .tolist()
        )

        return outlier_labels
