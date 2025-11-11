"""Normalization functions for EMAT sensor data."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Filenames


class NormalizationParameters:
    """
    Class to hold normalization parameters of an exponential-moving-average.
    """

    mean: np.ndarray
    max: np.ndarray
    total_bscans_seen: int

    def __init__(self, mean: np.ndarray | None = None, max: np.ndarray | None = None):
        """
        Initialize the NormalizationParameters instance.

        Args:
            mean: Mean value for normalization, as a NumPy array. Defaults to a 1x1 zero array.
            max: Max value for normalization, as a NumPy array. Defaults to a 1x1 zero array.
            total_bscans_seen: Number of iterations for normalization. Defaults to 0.
        """
        self.mean = mean if mean is not None else np.zeros((1, 1), dtype=np.float64)
        self.max = max if max is not None else np.zeros((1, 1), dtype=np.float64)
        self.total_bscans_seen = 0

    @classmethod
    def _get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.normalization_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path: The file path for the normalization parameters.
        """
        return Path(*[subdir, Dirnames.embedding_parameters, Filenames.normalization_parameters])

    def as_dict(self) -> dict[str, np.ndarray | int]:
        """
        Convert the NormalizationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {"mean": self.mean, "max": self.max}

    def save(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Save the normalization parameters to a file.
        Output path is defined as subdir/Dirnames.parameters/Filenames.normalization_parameters.

        Args:
            data_storage: The data storage backend to use for saving the parameters.
            subdir: Subdirectory where the parameters should be saved.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """

        file_path = self._get_file_path(subdir)
        with data_storage.open_write_stream(file_path) as file:
            np.save(file, self.as_dict(), allow_pickle=True)

        if logger:
            logger.info(f"Normalization parameters saved to: {file_path}")

    @classmethod
    def load(
        cls,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ) -> "NormalizationParameters":
        """
        Load the normalization parameters from a file and return a
        NormalizationParameters instance.

        Args:
            data_storage: The data storage backend to use for loading the parameters.
            subdir: Subdirectory where the parameters should be loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.

        Returns:
            NormalizationParameters: An instance of NormalizationParameters
                                     with loaded data, or a new instance if
                                     the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path(subdir)
        try:
            with data_storage.get(file_path) as data:
                loaded_data = np.load(data, allow_pickle=True).item()

            log_msg = f"Normalization parameters loaded from: {file_path}"
            logger.info(log_msg) if logger else print(log_msg)
            return cls(**loaded_data)
        except FileNotFoundError:
            error_msg = (
                f"Normalization parameters file not found at {file_path}. Returning new instance."
            )
            logger.warning(error_msg) if logger else print(error_msg)
            return cls()
        except Exception as e:
            error_msg = f"Failed to load normalization parameters from {file_path}: {e}."
            logger.error(error_msg)
            raise Exception(error_msg)

    def update(
        self,
        bscans: list[BScan],
        logger: Optional[logging.Logger] = None,
    ):
        """
        Update the normalization parameters from a file.

        This function updates the normalization parameters of the instance
        with the provided BScan data.

        Args:
            bscans: List of BScan objects containing the scan data to use for updating.
            logger: A logger object to use for logging messages.
        """
        current_max, current_mean = self._get_max_and_mean(bscans)

        current_bscan_cnt = len(bscans)
        self.mean = ((self.mean * self.total_bscans_seen) + (current_mean * current_bscan_cnt)) / (
            self.total_bscans_seen + current_bscan_cnt
        )
        self.max = np.maximum(self.max, current_max)

        self.total_bscans_seen += current_bscan_cnt
        log_msg = f"Normalization parameters updated for {current_bscan_cnt} BScans."
        logger.info(log_msg) if logger else print(log_msg)

    @staticmethod
    def _get_max_and_mean(bscans: list[BScan]) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the max and mean values of each BScan scan data.

        Args:
            bscans: List of BScan objects

        Returns:
            max and mean values of each BScan scan data.
        """
        scan_data_array = np.array([bscan.scan_data for bscan in bscans])
        mean_values = np.mean(np.mean(scan_data_array, axis=0), axis=1, keepdims=True)

        max_values = np.max(
            np.max(np.abs(scan_data_array - mean_values), axis=0),
            axis=(1, 2),
            keepdims=True,
        )
        return max_values, mean_values


def normalize_emat_sensor_data(
    bscans: list[BScan],
    normalization_parameters: NormalizationParameters,
    logger: Optional[logging.Logger] = None,
) -> list[BScan]:
    """
    Normalize the input data using the mean and max values of an exponential-
    moving-average from the normalization parameters.

    Args:
        bscans: List of BScan objects to normalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (mean and max).
        logger: A logger object to use for logging messages.

    Returns:
        list[BScan]: List of normalized BScans.
    """

    bscans_normalized = []

    for idx, bscan in enumerate(bscans):
        try:
            current_scan_data = bscan.scan_data.copy() - normalization_parameters.mean
            current_scan_data /= normalization_parameters.max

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
            raise Exception(error_msg)

        bscans_normalized.append(bscan_normalized)

    return bscans_normalized
