"""Functions and classes for outlier detection in autocalibration."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames


class OutlierDetectionModel(LocalOutlierFactor):
    """
    Class to for outlier detection in autocalibration.
    """

    def __init__(self, n_neighbors: int = 20):
        """
        Initialize the OutlierDetectionModel instance.

        Args:
            n_neighbors: Number of neighbors to use for outlier detection.
        """
        super().__init__(novelty=True, n_neighbors=n_neighbors, contamination="auto")

    @classmethod
    def get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as
                subdir/Dirnames.parameters/Filenames.outlier_detection_model.

        Args:
            subdir: Subdirectory where the model should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the outlier detection model.
        """
        return Path(*[subdir, Dirnames.parameters, Filenames.outlier_detection_model])

    def as_dict(self) -> dict:
        """
        Convert the OutlierDetectionModel instance to save.

        Returns:
            self as dict.
        """
        return self

    def fit_to_embeddings(
        self,
        embeddings: list[Embedding],
    ):
        """
        Fit the outlier detection model for the considered phase based on the provided embeddings.

        Args:
            embeddings: List of Embedding objects containing the embedding data used for fitting.
        """
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
        self.fit(embedding_array.reshape(len(embeddings), -1))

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
            self.predict(embedding_array.reshape(len(embeddings), -1)).astype(np.float16).tolist()
        )
        logger.info(
            f"Outlier detection model found {len(outlier_labels)} outlier labels."
        ) if logger else None

        return outlier_labels
