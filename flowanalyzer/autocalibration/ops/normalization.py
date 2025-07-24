import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

from flowanalyzer.utils.arrayutils import denorm_from_min_to_max, norm_from_min_to_max
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.locations import get_data_path


class NormalizationParameters:
    """
    Class to hold normalization parameters for different phases.
    """

    embedding_min: dict[np.ndarray]
    embedding_max: dict[np.ndarray]
    flow_min: dict[np.ndarray]
    flow_max: dict[np.ndarray]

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
            min: Min value for normalization, as a NumPy array. Defaults to a 1x1 zero array.
            max: Max value for normalization, as a NumPy array. Defaults to a 1x1 zero array.
        """
        self.embedding_min = embedding_min
        self.embedding_max = embedding_max
        self.flow_min = flow_min
        self.flow_max = flow_max

    @classmethod
    def _get_file_path(cls) -> Path:
        """Helper class method to get the common save/load file path."""
        data_path = Path(get_data_path())
        return (
            data_path
            / Dirnames.autocalibration_model
            / Filenames.autocalibration_normalization_parameters
        )

    def as_dict(self) -> dict[str, dict[str, np.ndarray | float]]:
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

    def fit(self, phase: str, embedding_data: np.ndarray, flow_data: np.ndarray):
        """
        Fit the normalization parameters for the considered phase based on the provided embeddings.

        Args:
            phase: The phase for which to fit the normalization parameters.
            embeddings: List of Embedding objects containing the embedding data to use for fitting.
        """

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
    Normalize the input data using the min and max values from the normalization parameters.

    Args:
        data: The input data to normalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (min and max).

    Returns:
        np.ndarray: The normalized data.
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
    Denormalize the input data using the min and max values from the normalization parameters.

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
    Normalize the input data using the min and max values from the normalization parameters.

    Args:
        data: The input data to normalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (min and max).

    Returns:
        np.ndarray: The normalized data.
    """
    # Apply min-max normalization

    normalized_embedding = norm_from_min_to_max(
        embedding_data,
        normalization_parameters.embedding_min[phase],
        normalization_parameters.embedding_max[phase],
    )
    return normalized_embedding
