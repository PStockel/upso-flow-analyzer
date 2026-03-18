"""Normalization functions for EMAT sensor data."""

import logging
from pathlib import Path

import numpy as np

from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.utils.filenames import Dirnames, Filenames


class BscanNormalizationParams(BaseParameters):
    """
    Class to hold normalization parameters for BScans that can be updated and applied to BScan data.
    """

    mean: np.ndarray
    maximum: np.ndarray
    std: np.ndarray
    metric: str

    def __init__(
        self,
        total_data_seen: int = 0,
        mean: np.ndarray = None,
        maximum: np.ndarray = None,
        std: np.ndarray = None,
        metric: str = "max",
    ):
        """
        Initialize the BscanNormalizationParams instance. For the correct behaviour of this class,
        ensure that the 'total_data_seen' parameter is initialized correctly as zero when
        creating a new class instance.

        Args:
            total_data_seen: Number of iterations for normalization. Defaults to 0.
            mean: Mean value for normalization, as a NumPy array. Defaults to a 1x1 zero array of
                complex128 type. Bscan data is complex-valued.
            maximum: Maximum value for normalization, as a NumPy array.
                    Defaults to a 1x1 one array of float64 type. Here, absolute values of BScan data
                    are considered.
            std: Standard deviation for normalization, as a NumPy array. Defaults to a
                1x1 one array of float64 type. Here, absolute values of BScan data are considered.
            metric: Metric for normalization
        """
        super().__init__(total_data_seen=total_data_seen)
        self.mean = mean if mean is not None else np.zeros((1, 1), dtype=np.complex128)
        self.maximum = maximum if maximum is not None else np.ones((1, 1), dtype=np.float64)
        self.std = std if std is not None else np.ones((1, 1), dtype=np.float64)
        self.metric = metric

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.normalization_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the normalization parameters.
        """
        return Path(*[subdir, Dirnames.parameters, Filenames.normalization_parameters])

    def as_dict(self) -> dict[str, np.ndarray | int]:
        """
        Convert the BscanNormalizationParams instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {
            **super().as_dict(),
            "mean": self.mean,
            "maximum": self.maximum,
            "std": self.std,
            "metric": self.metric,
        }

    def update(
        self,
        data: list[BScan],
        logger: logging.Logger | None = None,
        **kwargs,
    ):
        """
        Update the BscanNormalizationParams from a file.

        This function updates the BscanNormalizationParams instance
        with the provided BScan data.

        Args:
            data: List of BScan objects containing the scan data to use for updating.
            logger: A logger object to use for logging messages.
            **kwargs: Additional keyword arguments (not used).
        """
        current_mean, current_max, current_std = self._get_mean_max_std(bscans=data)
        current_bscan_cnt = len(data)

        if self.total_data_seen == 0:
            self.mean = current_mean
            self.maximum = current_max
            self.std = current_std
        else:
            self.mean = (
                (self.mean * self.total_data_seen) + (current_mean * current_bscan_cnt)
            ) / (self.total_data_seen + current_bscan_cnt)
            self.maximum = np.maximum(self.maximum, current_max)

            # Calculate pooled standard deviation
            nominator = (self.total_data_seen - 1) * (self.std**2) + (current_bscan_cnt - 1) * (
                current_std**2
            )
            denominator = self.total_data_seen + current_bscan_cnt - 2
            self.std = np.sqrt(nominator / denominator)

        self.total_data_seen += current_bscan_cnt

        self.validate()
        log_msg = (
            f"{self.__class__.__name__} updated for {current_bscan_cnt} BScans. "
            f"Total data seen: {self.total_data_seen}."
        )
        logger.info(log_msg) if logger else print(log_msg)

    @staticmethod
    def _get_mean_max_std(bscans: list[BScan]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get the mean, max and standard deviation values of each BScan scan data.

        Args:
            bscans: List of BScan objects

        Returns:
            mean, max and standard deviation values of each BScan scan data.
        """
        scan_data_array = np.array([bscan.scan_data for bscan in bscans])
        mean_values = np.mean(np.mean(scan_data_array, axis=0), axis=1, keepdims=True)

        absolute_deviations = np.abs(scan_data_array - mean_values)
        max_values = np.max(
            absolute_deviations,
            axis=(0, 2, 3),
            keepdims=True,
        )[0]

        std_values = np.std(
            absolute_deviations,
            axis=(0, 2, 3),
            keepdims=True,
        )[0]

        return mean_values, max_values, std_values

    def validate(self) -> bool:
        """Validate the normalization parameters. Will raise ValueError if invalid.

        Returns:
            bool: True if validation passes.
        Raises:
            ValueError: if any parameter is invalid.
        """

        if self.metric not in {"max", "std"}:
            raise ValueError(f"Metric must be either 'max' or 'std'. Got {self.metric=} instead.")

        super().validate()
        self._validate_array_properties()
        self._validate_state_consistency(skip_keys=["metric"])
        self._validate_data_quality(skip_keys=["metric"])
        self._validate_post_processing_requirements()

        return True

    def _validate_array_properties(self) -> None:
        """Validate array types and shapes.

        Raises:
            ValueError: If any array property validation fails.
        """
        # Check array types
        for param_name, param_value in [
            ("mean", self.mean),
            ("max", self.maximum),
            ("std", self.std),
        ]:
            if not isinstance(param_value, np.ndarray):
                raise ValueError(f"{param_name} must be a numpy ndarray")

            if param_name == "mean":
                if not np.issubdtype(param_value.dtype, np.complexfloating):
                    raise ValueError(
                        f"{param_name} must have complex floating "
                        f"point dtype, got {param_value.dtype}"
                    )
            elif not np.issubdtype(param_value.dtype, np.floating):
                raise ValueError(
                    f"{param_name} must have floating point dtype, got {param_value.dtype}"
                )

        # Check array shapes, batchsize and channel dimensions must match
        if not (self.mean.ndim == self.maximum.ndim == self.std.ndim):
            raise ValueError(
                f"All parameters must have the same number of dimensions. Got "
                f"{self.mean.ndim=}, {self.maximum.ndim=}, {self.std.ndim=}"
            )
        if not (self.mean.shape[0] == self.maximum.shape[0] == self.std.shape[0]):
            raise ValueError(
                f"First dimension size mismatch: mean {self.mean.shape[0]}, "
                f"max {self.maximum.shape[0]}, std {self.std.shape[0]}"
            )
        if not (self.mean.shape[1] == self.maximum.shape[1] == self.std.shape[1]):
            raise ValueError(
                f"Second dimension size mismatch: mean {self.mean.shape[1]}, "
                f"max {self.maximum.shape[1]}, std {self.std.shape[1]}"
            )

    def _validate_post_processing_requirements(self) -> None:
        """Validate requirements specific to processed data and chosen metric.

        Raises:
            ValueError: if any post-processing requirement is not met.
        """
        if self.total_data_seen > 0:
            if self.metric == "std" and np.any(self.std <= 0):
                raise ValueError("Standard deviation must be positive when data has been processed")
            elif self.metric == "max" and np.any(self.maximum <= 0):
                raise ValueError("Max values must be positive when data has been processed")

    def apply(self, data: list[BScan], logger: logging.Logger | None = None) -> list[BScan]:
        """
        Apply normalization to the given BScan data.

        Args:
            data: List of BScan objects to normalize.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            list[BScan]: A new list of BScans with normalization applied.
        """

        self.validate()

        normalized_bscans = self._apply_normalization(bscans=data)
        return normalized_bscans

    def _apply_normalization(
        self,
        bscans: list[BScan],
        logger: logging.Logger | None = None,
    ) -> list[BScan]:
        """
        Normalize the input data using the mean and max values of an exponential-
        moving-average from the normalization parameters.

        Args:
            bscans: List of BScan objects to normalize.
            logger: A logger object to use for logging messages.

        Returns:
            list[BScan]: List of normalized BScans.

        Raises:
            Exception: If an error occurs during normalization of a BScan.
        """
        bscans_normalized = []

        for idx, bscan in enumerate(bscans):
            try:
                current_scan_data = bscan.scan_data.copy() - self.mean

                if self.metric == "max":
                    current_scan_data /= self.maximum
                elif self.metric == "std":
                    current_scan_data /= self.std

                bscan_normalized = BScan(
                    timestamp=bscan.timestamp,
                    scan_data=current_scan_data,
                    ascan_sampling_time=bscan.ascan_sampling_time,
                    source_file=bscan.source_file,
                    measurement_names=bscan.measurement_names,
                )
            except Exception as error:
                error_msg = (
                    f"Error normalizing BScan index {idx} from {bscan.source_file} at "
                    f"{bscan.timestamp}: {error}"
                )
                if logger:
                    logger.error(error_msg)
                raise RuntimeError(error_msg) from error

            bscans_normalized.append(bscan_normalized)

        return bscans_normalized
