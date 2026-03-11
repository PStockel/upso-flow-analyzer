"""This module provides functionality for normalizing and de-normalizing embedding data"""

import logging
import warnings
from pathlib import Path

import numpy as np

from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.utils.arrayutils import norm_to_standard
from flowanalyzer.utils.filenames import Dirnames, Filenames


class EmbeddingNormalizationParams(BaseParameters):
    """
    Class to hold normalization parameters for embedding data.
    """

    embedding_shift: np.ndarray
    embedding_scale: np.ndarray
    dims_to_ignore: np.ndarray
    scale_metric: str
    relative_noise_floor: float
    min_scale_threshold: float
    outlier_threshold: float

    def __init__(
        self,
        total_data_seen: int = 0,
        embedding_shift: np.ndarray = None,
        embedding_scale: np.ndarray = None,
        dims_to_ignore: np.ndarray = None,
        scale_metric: str = "std",
        relative_noise_floor: float = 0.1,
        min_scale_threshold: float = 1e-5,
        outlier_threshold: float = 1000.0,
    ):
        """
        Initialize the EmbeddingNormalizationParams instance.

        Args:
            total_data_seen: Total amount of data seen for these parameters. Default is 0.
            embedding_shift: Shift value (e.g., mean or median) for embedding normalization,
                as a NumPy array. Default to a 1x1 zero array.
            embedding_scale: Scale value (e.g., std: standard deviation or iqr: interquartile range)
                for embedding normalization, as a NumPy array. Default to a 1x1 array with value 1.
            dims_to_ignore: Indices of embedding dimensions to ignore during normalization since
                they have low variance (probably noise).
                Defaults to an empty array.
            scale_metric: Define which metric should be used for scaling the flow.
                Can be either 'std' (standard deviation) or 'iqr' (interquartile range)
            relative_noise_floor: Factor to determine low-variance features for clipping.
            min_scale_threshold: Minimum threshold for scale values to avoid division by zero.
            outlier_threshold: Threshold for identifying massive outliers in the normalized
                embedding data. Embeddings with identified outliers will be removed from the data.
        """
        super().__init__(total_data_seen=total_data_seen)

        self.embedding_shift = (
            embedding_shift if embedding_shift is not None else np.array([[0.0]], dtype=np.float64)
        )

        self.embedding_scale = (
            embedding_scale if embedding_scale is not None else np.array([[1.0]], dtype=np.float64)
        )

        self.dims_to_ignore = (
            dims_to_ignore if dims_to_ignore is not None else np.array([], dtype=int)
        )

        self.scale_metric = scale_metric
        self.relative_noise_floor = relative_noise_floor
        self.min_scale_threshold = min_scale_threshold
        self.outlier_threshold = outlier_threshold

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as
        subdir/Dirnames.parameters/Filenames.normalization_parameters_embedding.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
        Returns:
            Path to the file path for the normalization parameters.
        """
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.normalization_parameters_embedding,
            ]
        )

    def as_dict(self) -> dict:
        """
        Convert the EmbeddingNormalizationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {
            **super().as_dict(),
            "embedding_shift": self.embedding_shift,
            "embedding_scale": self.embedding_scale,
            "dims_to_ignore": self.dims_to_ignore,
            "scale_metric": self.scale_metric,
            "relative_noise_floor": self.relative_noise_floor,
            "min_scale_threshold": self.min_scale_threshold,
            "outlier_threshold": self.outlier_threshold,
        }

    def update(self, data: list[Embedding], logger: logging.Logger | None = None, **kwargs) -> None:
        """
        Update the normalization parameters based on the provided embedding data.

        Args:
            data: List of Embedding objects containing the embedding data to use for
                fitting.
            logger: Optional logger for logging information during the update process.

        Raises:
            ValueError: If scale_metric is not 'std' or 'iqr'.
        """
        embeddings_array = np.array([embedding.embedding_data for embedding in data])
        new_data_cnt = len(data)

        if self.scale_metric == "iqr":
            new_embedding_shift = np.median(embeddings_array, axis=0, keepdims=True)
            new_embedding_scale = np.percentile(
                embeddings_array, 75, axis=0, keepdims=True
            ) - np.percentile(embeddings_array, 25, axis=0, keepdims=True)
        elif self.scale_metric == "std":
            new_embedding_shift = np.mean(embeddings_array, axis=0, keepdims=True)
            new_embedding_scale = np.std(embeddings_array, axis=0, keepdims=True)
        else:
            raise ValueError(
                f"'scale_metric' must be either 'std' or 'iqr'. Got {self.scale_metric}"
            )

        if self.total_data_seen == 0:
            self.embedding_shift = new_embedding_shift
            self.embedding_scale = new_embedding_scale
            total_data_cnt = new_data_cnt
        else:
            total_data_cnt = self.total_data_seen + new_data_cnt

            self.embedding_shift = self.embedding_shift * (
                self.total_data_seen / total_data_cnt
            ) + new_embedding_shift * (new_data_cnt / total_data_cnt)

            self.embedding_scale = self.embedding_scale * (
                self.total_data_seen / total_data_cnt
            ) + new_embedding_scale * (new_data_cnt / total_data_cnt)

        if np.any(self.embedding_scale <= self.min_scale_threshold):
            zero_indices = np.where(self.embedding_scale <= self.min_scale_threshold)
            self.embedding_scale[zero_indices] = 1.0
            log_msg = (
                f"{len(zero_indices[0])} embedding dimensions have zero or negative variance "
                f"at indices: {zero_indices[1]}. Setting scale to 1.0 to "
                f"prevent division by zero for these dimensions."
            )
            logger.warning(log_msg) if logger else warnings.warn(
                log_msg, RuntimeWarning, stacklevel=2
            )

        mean_scale = np.mean(self.embedding_scale)

        # Determine dimensions to ignore based on relative noise floor
        # This step is important, since we can only see a limited amount of data during fitting
        # and some dimensions might appear to have very low variance just by chance. If these
        # dimensions are not ignored, they can lead to massive flowestimation outliers.
        self.dims_to_ignore = np.argwhere(
            np.squeeze(self.embedding_scale) < 3 * mean_scale * self.relative_noise_floor
        )

        self.total_data_seen = total_data_cnt
        self.validate()

        log_msg = (
            f"{self.__class__.__name__} updated by {new_data_cnt} embeddings. "
            f"Total data seen: {self.total_data_seen}."
        )
        logger.info(log_msg) if logger else print(log_msg)

    def validate(self) -> bool:
        """
        Validate the normalization parameters.

        Returns:
            bool: True if parameters are valid

        Raises:
            ValueError: if parameters are invalid
        """
        if self.scale_metric not in {"std", "iqr"}:
            raise ValueError(
                f"scale_metric for EmbeddingNormalizationParams "
                f"must be 'std' or 'iqr', got {self.scale_metric}"
            )

        # reuse basic checks for data qualitiy and state consistency
        super().validate()

        self._validate_relative_noise_floor()
        self._validate_embedding_shift()
        self._validate_embedding_scale()
        self._validate_dims_to_ignore()
        self._validate_state_consistency(skip_keys=["scale_metric", "relative_noise_floor"])
        self._validate_data_quality(skip_keys=["scale_metric", "relative_noise_floor"])

        if self.embedding_shift.shape != self.embedding_scale.shape:
            raise ValueError(
                f"Shape mismatch between embedding_shift {self.embedding_shift.shape} "
                f"and embedding_scale {self.embedding_scale.shape}"
            )

        return True

    def _validate_relative_noise_floor(self) -> None:
        """
        Validate relative_noise_floor parameter.
        Raises:
            ValueError: If relative_noise_floor is invalid.
        """
        if not isinstance(self.relative_noise_floor, (float, int)):
            raise ValueError("relative_noise_floor must be a float or int.")
        if self.relative_noise_floor < 0:
            raise ValueError("relative_noise_floor must be non-negative factor.")
        if self.relative_noise_floor > 1.0:
            raise ValueError("relative_noise_floor should typically be <= 1.0")

    def _validate_dims_to_ignore(self) -> None:
        """
        Validate dims_to_ignore parameter.
        Raises:
            ValueError: If dims_to_ignore is invalid.
        """
        if not isinstance(self.dims_to_ignore, np.ndarray):
            raise ValueError("dims_to_ignore must be a numpy ndarray.")

        if not np.issubdtype(self.dims_to_ignore.dtype, np.integer):
            raise ValueError("dims_to_ignore must be of integer dtype.")

        # Skip validation for empty arrays
        if self.dims_to_ignore.size == 0:
            return

        # Handle both 1D and 2D arrays (argwhere returns 2D)
        indices = (
            self.dims_to_ignore.flatten() if self.dims_to_ignore.ndim > 1 else self.dims_to_ignore
        )

        if np.any(indices < 0):
            raise ValueError("dims_to_ignore contains negative indices.")

        # Check bounds against embedding dimensions
        max_dim = self.embedding_shift.shape[1]  # Both shift and scale should have same shape
        if np.any(indices >= max_dim):
            raise ValueError(
                f"dims_to_ignore contains indices out of bounds. "
                f"Max valid index: {max_dim - 1}, "
                f"Found: {indices[indices >= max_dim]}"
            )

    def _validate_embedding_scale(self) -> None:
        """
        Validate embedding_scale parameter.

        Raises:
            ValueError: If embedding_scale is invalid.
        """
        if not isinstance(self.embedding_scale, np.ndarray):
            raise ValueError("embedding_scale must be a numpy ndarray.")

        if not np.issubdtype(self.embedding_scale.dtype, np.floating):
            raise ValueError("embedding_scale must be of floating point dtype.")

        # Check for finite values
        if not np.all(np.isfinite(self.embedding_scale)):
            raise ValueError("embedding_scale contains non-finite values (NaN or infinity).")
        # Scale validation depends on metric
        if self.scale_metric == "std":
            if np.any(self.embedding_scale <= 0):
                raise ValueError("embedding_scale must be positive when scale_metric is 'std'.")
        elif self.scale_metric == "iqr":
            if np.any(self.embedding_scale < 0):
                raise ValueError("embedding_scale must be non-negative when scale_metric is 'iqr'.")

    def _validate_embedding_shift(self) -> None:
        """
        Validate embedding_shift parameter.

        Raises:
            ValueError: If embedding_shift is invalid.
        """
        if not isinstance(self.embedding_shift, np.ndarray):
            raise ValueError("embedding_shift must be a numpy ndarray.")

        if not np.issubdtype(self.embedding_shift.dtype, np.floating):
            raise ValueError("embedding_shift must be of floating point dtype.")

        # Check for finite values
        if not np.all(np.isfinite(self.embedding_shift)):
            raise ValueError("embedding_shift contains non-finite values (NaN or infinity).")

    def apply(self, data: list[Embedding], logger: logging.Logger | None = None) -> list[Embedding]:
        """
        Apply embedding preprocessing to a given set of embeddings  for all phases.

        Args:
            data: List of Embedding objects to to apply preprocessing to.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            list[Embedding]: A new list of Embeddings with preprocessing
                applied.
        """

        self.validate()

        normalized_embeddings = self._apply_normalization(embeddings=data)
        return normalized_embeddings

    def _apply_normalization(
        self,
        embeddings: list[Embedding],
    ) -> list[Embedding]:
        """
        Normalize the embedding data using the shift and scale values from the normalization
            parameters. The specified dimensions to ignore will be set to zero.
        Args:
            embeddings: The embedding data to normalize.

        Returns:
            list[Embedding]: The normalized data.
        """
        embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
        embedding_array = norm_to_standard(
            array=embedding_array,
            mean=self.embedding_shift,
            std=self.embedding_scale,
        )
        embedding_array[:, self.dims_to_ignore] = 0.0

        # identify massive outliers and remove them
        outlier_mask = (
            (np.abs(embedding_array) > self.outlier_threshold)
            | np.isnan(embedding_array)
            | np.isinf(embedding_array)
        )
        outlier_idx = np.where(np.any(outlier_mask, axis=1))[0]

        normalized_embeddings = [
            Embedding(
                timestamp=embedding.timestamp,
                embedding_data=embedding_array[idx],
                source_file=embedding.source_file,
                temperature=embedding.temperature,
            )
            for idx, embedding in enumerate(embeddings)
            if idx not in outlier_idx
        ]

        return normalized_embeddings
