"""This module provides functionality for normalizing and denormalizing flow and embedding data"""

import io
import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.arrayutils import denorm_from_min_to_max, norm_from_min_to_max
from flowanalyzer.utils.filenames import Dirnames, Filenames


class NormalizationParameters:
    """
    Class to hold normalization parameters for different phases.
    """

    embedding_min: dict[str, np.ndarray]
    embedding_max: dict[str, np.ndarray]
    flow_min: dict[str, np.ndarray]
    flow_max: dict[str, np.ndarray]

    def __init__(
        self,
        embedding_min: Optional[dict[str, np.ndarray]] = {},
        embedding_max: Optional[dict[str, np.ndarray]] = {},
        flow_min: Optional[dict[str, Union[np.ndarray, float]]] = {},
        flow_max: Optional[dict[str, Union[np.ndarray, float]]] = {},
    ):
        """
        Initialize the NormalizationParameters instance.

        Args:
            embedding_min: Min value for embedding normalization, as a NumPy array.
                Default to a 1x1 zero array.
            embedding_max: Max value for embedding normalization, as a NumPy array.
                Default to a 1x1 zero array.
            flow_min: Min value for flow normalization, as a NumPy array or float.
                Default to a 1x1 zero array.
            flow_max: Max value for flow normalization, as a NumPy array or float.
                Default to a 1x1 zero array.
        """
        self.embedding_min = embedding_min
        self.embedding_max = embedding_max
        self.flow_min = flow_min
        self.flow_max = flow_max

    @classmethod
    def _get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.autocalibration_parameters/Filenames.
        autocalibration_normalization_parameters.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path to the file path for the normalization parameters.
        """
        return Path(
            *[
                subdir,
                Dirnames.autocalibration_parameters,
                Filenames.normalization_parameters,
            ]
        )

    def as_dict(self) -> dict[str, dict[str, Union[np.ndarray, float]]]:
        """
        Convert the NormalizationParameters instance to a dictionary.

        Returns:
            dict: Dictionary representation of the normalization parameters.
        """
        return {
            "embedding_min": self.embedding_min,
            "embedding_max": self.embedding_max,
            "flow_min": self.flow_min,
            "flow_max": self.flow_max,
        }

    def save(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Save the normalization parameters to a file.
        Output path is defined as subdir/Dirnames.autocalibration_parameters/Filenames.
        autocalibration_normalization_parameters.

        Args:
            data_storage: DataStorage object to use for saving the parameters.
            subdir: Subdirectory where the parameters should be saved.
                        E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """
        file_path = self._get_file_path(subdir=subdir)
        with io.BytesIO() as buffer:
            np.save(buffer, self.as_dict(), allow_pickle=True)
            buffer.seek(0)
            data_storage.mkdir(file_path.parent, exist_ok=True)
            data_storage.put(file_path, buffer)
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
            data_storage: DataStorage object to use for loading the parameters.
            subdir: Subdirectory where the parameters should be loaded from.
                        E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.

        Returns:
            NormalizationParameters: An instance of NormalizationParameters
                                     with loaded data, or a new instance if
                                     the file doesn't exist or loading fails.
        """
        file_path = cls._get_file_path(subdir=subdir)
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

    def reset(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Reset the normalization parameters by saving a new, default instance in the file.

        Args:
            data_storage: The data storage backend to use for saving the parameters.
            subdir: Subdirectory where the parameters should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
            logger: A logger object to use for logging messages.
        """
        self.__init__()
        self.save(data_storage=data_storage, subdir=subdir, logger=logger)
        log_msg = f"Normalization parameters reset to default values: {self.as_dict()}"
        logger.info(log_msg) if logger else print(log_msg)

    def update(self, phase: str, embedding_data: np.ndarray, flow_data: np.ndarray):
        """
        Fit the normalization parameters for the considered phase based on the provided embeddings.

        Args:
            phase: The phase for which to fit the normalization parameters.
            embedding_data: List of Embedding objects containing the embedding data to use for
                fitting.
            flow_data: FlowData object containing the flow data to use for fitting.
        """

        if phase in self.embedding_min:
            self.embedding_min[phase] = np.minimum(
                self.embedding_min[phase], np.min(embedding_data, axis=0, keepdims=True)
            )
            self.embedding_max[phase] = np.maximum(
                self.embedding_max[phase], np.max(embedding_data, axis=0, keepdims=True)
            )
            self.flow_min[phase] = np.minimum(
                self.flow_min[phase], np.min(flow_data, axis=0, keepdims=True)
            )
            self.flow_max[phase] = np.maximum(
                self.flow_max[phase], np.max(flow_data, axis=0, keepdims=True)
            )
        else:
            self.embedding_min[phase] = np.min(embedding_data, axis=0, keepdims=True)
            self.embedding_max[phase] = np.max(embedding_data, axis=0, keepdims=True)
            self.flow_min[phase] = np.min(flow_data, axis=0, keepdims=True)
            self.flow_max[phase] = np.max(flow_data, axis=0, keepdims=True)


def normalize_flows(
    phase: str,
    flow_data: np.ndarray,
    normalization_parameters: NormalizationParameters,
) -> np.ndarray:
    """
    Normalize the flow data using the min and max values from the normalization parameters.

    Args:
        phase: The phase for which to normalize the data.
        flow_data: The input flow data to normalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (min and max).

    Returns:
        np.ndarray: The normalized flow data.
    """
    # Apply min-max normalization

    normalized_flow = norm_from_min_to_max(
        flow_data,
        normalization_parameters.flow_min[phase],
        normalization_parameters.flow_max[phase],
    )
    return normalized_flow


def denormalize_flows(
    phase: str,
    flow_data: Union[float, np.ndarray],
    normalization_parameters: NormalizationParameters,
) -> np.ndarray:
    """
    Denormalize the flow data using the min and max values from the normalization parameters.

    Args:
        phase: The phase for which to denormalize the data.
        flow_data: The normalized flow data to denormalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (min and max).

    Returns:
        np.ndarray: The denormalized data.
    """
    # Apply inverse min-max normalization

    denormalized_flow = denorm_from_min_to_max(
        flow_data,
        normalization_parameters.flow_min[phase],
        normalization_parameters.flow_max[phase],
    )
    return denormalized_flow


def normalize_embeddings(
    phase: str,
    embedding_data: np.ndarray,
    normalization_parameters: NormalizationParameters,
) -> np.ndarray:
    """
    Normalize the embedding data using the min and max values from the normalization parameters.

    Args:
        phase: The phase for which to normalize the data.
        embedding_data: The embedding data to normalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (min and max).

    Returns:
        np.ndarray: The normalized data.
    """
    normalized_embedding = norm_from_min_to_max(
        embedding_data,
        normalization_parameters.embedding_min[phase],
        normalization_parameters.embedding_max[phase],
    )
    return normalized_embedding
