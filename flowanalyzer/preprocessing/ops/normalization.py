"""Normalization functions for EMAT sensor data."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from flowanalyzer.data.sensordata.bscan import BScan
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.locations import get_data_path


class NormalizationParameters:
    """
    Class to hold normalization parameters of an exponential-moving-average.
    """

    mean: np.ndarray
    max: np.ndarray
    num: int

    def __init__(self, mean: np.ndarray | None = None, max: np.ndarray | None = None, num: int = 0):
        """
        Initialize the NormalizationParameters instance.

        Args:
            mean: Mean value for normalization, as a NumPy array. Defaults to a 1x1 zero array.
            max: Max value for normalization, as a NumPy array. Defaults to a 1x1 zero array.
            num: Number of iterations for normalization. Defaults to 0.
        """
        self.mean = mean if mean is not None else np.zeros((1, 1), dtype=np.float64)
        self.max = max if max is not None else np.zeros((1, 1), dtype=np.float64)
        self.num = num

    @classmethod
    def _get_file_path(cls) -> Path:
        """Helper class method to get the common save/load file path."""
        data_path = Path(get_data_path())
        return data_path / Dirnames.model / Filenames.normalization_parameters

    def as_dict(self) -> dict[str, np.ndarray | int]:
        """
        Convert the NormalizationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {"mean": self.mean, "max": self.max, "num": self.num}

    def save(self, logger: Optional[logging.Logger] = None):
        """
        Save the normalization parameters to a file.

        Args:
            logger: A logger object to use for logging messages.
        """
        file_path = self._get_file_path()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(file_path, self.as_dict(), allow_pickle=True)
        if logger:
            logger.info(f"Normalization parameters saved to: {file_path}")

    @classmethod
    def load(cls, logger: Optional[logging.Logger] = None) -> "NormalizationParameters":
        """
        Load the normalization parameters from a file and return a
        NormalizationParameters instance.

        Args:
            logger: A logger object to use for logging messages.

        Returns:
            NormalizationParameters: An instance of NormalizationParameters
                                     with loaded data, or a new instance if
                                     the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path()
        try:
            loaded_data = np.load(file_path, allow_pickle=True).item()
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

    def reset(self, logger: Optional[logging.Logger] = None):
        """
        Reset the normalization parameters by saving a new, default instance in the file.

        Args:
            logger: A logger object to use for logging messages.
        """
        self.__init__()
        self.save(logger=logger)
        log_msg = f"Normalization parameters reset to default values: {self.as_dict()}"
        logger.info(log_msg) if logger else print(log_msg)

    def update(
        self, bscans: list[BScan], window_size: int = 100, logger: Optional[logging.Logger] = None
    ):
        """
        Update the normalization parameters (exponential-moving-average of mean
        and max as well as number of iterations) from a file.

        This function updates the normalization parameters of the instance
        with the provided BScan data using an exponential moving average (EMA), and
        then saves the updated parameters back to the file.

        Args:
            bscans: List of BScan objects containing the scan data to use for updating.
            window_size: Size of the normalization window for EMA.
            logger: A logger object to use for logging messages.
        """
        for bscan in bscans:
            exponential_moving_average(
                normalization_parameters=self,
                scan_data=bscan.scan_data,
                window_size=window_size,
            )

        self.save(logger=logger)
        log_msg = f"Normalization parameters updated and saved for {len(bscans)} BScans."
        logger.info(log_msg) if logger else print(log_msg)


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
            current_scan_data = bscan.scan_data - normalization_parameters.mean
            current_scan_data /= normalization_parameters.max

            bscan_normalized = BScan(
                timestamp=bscan.timestamp,
                scan_data=current_scan_data,
                ascan_sampling_time=bscan.ascan_sampling_time,
                scr_file=bscan.scr_file,
                measurement_names=bscan.measurement_names,
            )
        except Exception as error:
            error_msg = (
                f"Error normalizing BScan index {idx} from {bscan.scr_file} at "
                f"{bscan.timestamp}: {error}"
            )
            if logger:
                logger.error(error_msg)
            raise Exception(error_msg)

        bscans_normalized.append(bscan_normalized)

    return bscans_normalized


def exponential_moving_average(
    normalization_parameters: NormalizationParameters, scan_data: np.ndarray, window_size: int = 100
) -> NormalizationParameters:
    """
    Calculate the exponential-moving-average of the normalization_parameters including
    mean and max as well as number of iterations.

    Args:
        normalization_parameters: NormalizationParameters object containing the current
            normalization parameters. This object will be updated in place.
        scan_data: The current scan data as a NumPy array.
            Assumed to be 3D (e.g., (time_steps, depth_bins, freq_bins)).
            The mean and max are calculated across axis (1, 2).
        window_size: Effective window size for the EMA calculation, influencing the alpha value.

    Returns:
        NormalizationParameters: The updated NormalizationParameters object.
                                 (Note: The object is updated in place.)
    """
    current_mean = np.mean(scan_data, axis=1, keepdims=True)
    current_max = np.max(np.abs(scan_data - current_mean), axis=(1, 2), keepdims=True)

    alpha = max(2.0 / (normalization_parameters.num + 2), 1.0 / window_size)

    normalization_parameters.mean = (
        alpha * current_mean + (1 - alpha) * normalization_parameters.mean
    )
    normalization_parameters.max = alpha * current_max + (1 - alpha) * normalization_parameters.max
    normalization_parameters.num += 1
