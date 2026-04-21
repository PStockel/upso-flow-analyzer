"""Functions and classes for outlier detection in autocalibration."""

import logging
from pathlib import Path

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from flowanalyzer.data.baseauxiliarymodel import BaseAuxiliaryModel
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.filenames import Dirnames, Filenames


class OutlierDetectionModel(BaseAuxiliaryModel):
    """
    Class to for outlier detection in autocalibration.
    """

    model: LocalOutlierFactor
    n_neighbors: int

    def __init__(
        self,
        train_data_len: int = 0,
        model: LocalOutlierFactor | None = None,
        n_neighbors: int = 20,
    ):
        """
        Initialize the OutlierDetectionModel instance.

        Args:
            model: Predefined LocalOutlierFactor model. If None, a new model is created.
            n_neighbors: Number of neighbors to use for outlier detection.
        """
        super().__init__(train_data_len=train_data_len)
        self.n_neighbors = n_neighbors
        self.model = (
            model
            if model is not None
            else LocalOutlierFactor(
                novelty=True, n_neighbors=self.n_neighbors, contamination="auto"
            )
        )

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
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
        return {**super().as_dict(), "n_neighbors": self.n_neighbors, "model": self.model}

    def fit(
        self,
        data: list[Embedding],
        logger: logging.Logger | None = None,
    ):
        """
        Fit the outlier detection model for the considered phase based on the provided embeddings.

        Args:
            data: List of Embedding objects containing the embedding data used for fitting.
            logger: A logger object to use for logging messages. Optional defaults to None.
        """
        embedding_array = np.array([embedding.get_combined_embedding() for embedding in data])
        self.model.fit(embedding_array.reshape(len(data), -1))
        self.train_data_len = len(data)
        if logger:
            logger.info(f"Outlier detection model fitted on {self.train_data_len} embeddings.")

    def apply(
        self,
        data: list[Embedding],
        logger: logging.Logger | None = None,
    ) -> list[float]:
        """
        Apply Outlier detection model. Detects outliers in the provided embeddings using the
            specified outlier detection model.

        Args:
            data: List of embeddings to reduce.
            logger: A logger object to use for logging messages. Optional defaults to None.

        Returns:
            list[float]: List of boolean values indicating the presence of outliers
                        (-1: outlier, 1: inlier).
        """

        self.validate()

        embedding_array = np.array([embedding.get_combined_embedding() for embedding in data])
        outlier_labels = (
            self.model.predict(embedding_array.reshape(len(data), -1)).astype(np.float16).tolist()
        )
        if logger:
            logger.info(f"Outlier detection model calculated {len(outlier_labels)} outlier labels.")

        return outlier_labels

    def validate(self) -> bool:
        """
        Validate the OutlierDetectionModel instance.

        Raises:
            ValueError: If any of the model parameters are invalid.

        Returns:
            bool: True if the model is valid.
        """
        super().validate()

        if not isinstance(self.n_neighbors, int) or self.n_neighbors <= 0:
            raise ValueError(
                f"OutlierDetectionModel 'n_neighbors' must be a positive integer, "
                f"got {self.n_neighbors}."
            )

        return True
