"""This module provides functionality for normalizing and denormalizing flow and embedding data"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.arrayutils import denorm_from_standard, norm_to_standard
from flowanalyzer.utils.filenames import Dirnames, Filenames


class NormalizationParameters:
    """
    Class to hold normalization parameters for different phases.
    """

    embedding_shift: np.ndarray
    embedding_scale: np.ndarray
    embedding_clip_idx: np.ndarray
    flow_shift: dict[str, np.ndarray]
    flow_scale: dict[str, np.ndarray]
    use_robust_scaler: bool
    noise_clip_factor: float

    def __init__(  # noqa: PLR0913
        self,
        embedding_shift: Optional[np.ndarray] = np.array([[0.0]]),
        embedding_scale: Optional[np.ndarray] = np.array([[1.0]]),
        embedding_clip_idx: Optional[np.ndarray] = np.array([[]]),
        flow_shift: Optional[dict[str, Union[np.ndarray, float]]] = {},
        flow_scale: Optional[dict[str, Union[np.ndarray, float]]] = {},
        use_robust_scaler: bool = False,
        noise_clip_factor: float = 0.1,
    ):
        """
        Initialize the NormalizationParameters instance.

        Args:
            embedding_shift: Shift value (e.g., mean or median) for embedding normalization,
                as a NumPy array. Default to a 1x1 zero array.
            embedding_scale: Scale value (e.g., std or IQR) for embedding normalization,
                as a NumPy array. Default to a 1x1 zero array.
            embedding_clip_idx: Indices to clip embedding values, as a NumPy array.
                Default to an empty array.
            flow_shift: Shift value (e.g., mean or median) for flow normalization,
                as a dict of NumPy arrays or floats per phase. Default empty dict.
            flow_scale: Scale value (e.g., std or IQR) for flow normalization,
                as a dict of NumPy arrays or floats per phase. Default empty dict.
            use_robust_scaler: Whether to use robust scaling for normalization.
        """
        self.embedding_shift = embedding_shift
        self.embedding_scale = embedding_scale
        self.embedding_clip_idx = embedding_clip_idx
        self.flow_shift = flow_shift
        self.flow_scale = flow_scale
        self.use_robust_scaler = use_robust_scaler
        self.noise_clip_factor = noise_clip_factor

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
            "embedding_shift": self.embedding_shift,
            "embedding_scale": self.embedding_scale,
            "embedding_clip_idx": self.embedding_clip_idx,
            "flow_shift": self.flow_shift,
            "flow_scale": self.flow_scale,
            "use_robust_scaler": self.use_robust_scaler,
            "noise_clip_factor": self.noise_clip_factor,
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

    def update(self, embeddings: list[Embedding], flowdata_for_phases: dict[str, list[FlowData]]):
        """
        Fit the normalization parameters for the considered phase based on the provided embeddings.

        Args:
            phase: The phase for which to fit the normalization parameters.
            embedding_data: List of Embedding objects containing the embedding data to use for
                fitting.
            flow_data: FlowData object containing the flow data to use for fitting.
        """

        embeddings_array = np.array([embedding.embedding_data for embedding in embeddings])

        if self.use_robust_scaler:
            self.embedding_shift = np.median(embeddings_array, axis=0, keepdims=True)
            self.embedding_scale = np.percentile(
                embeddings_array, 75, axis=0, keepdims=True
            ) - np.percentile(embeddings_array, 25, axis=0, keepdims=True)
        else:
            self.embedding_shift = np.mean(embeddings_array, axis=0, keepdims=True)
            self.embedding_scale = np.std(embeddings_array, axis=0, keepdims=True)

        mean_scale = np.mean(self.embedding_scale)

        self.embedding_clip_idx = np.argwhere(
            np.squeeze(self.embedding_scale) < mean_scale * self.noise_clip_factor
        )

        for phase, flowdata_per_phase in flowdata_for_phases.items():
            flow_array = np.array([flowdata.flowrate for flowdata in flowdata_per_phase])
            if self.use_robust_scaler:
                self.flow_shift[phase] = np.median(flow_array, axis=0, keepdims=True)
                self.flow_scale[phase] = np.percentile(
                    flow_array, 75, axis=0, keepdims=True
                ) - np.percentile(flow_array, 25, axis=0, keepdims=True)
            else:
                self.flow_shift[phase] = np.mean(flow_array, axis=0, keepdims=True)
                self.flow_scale[phase] = np.std(flow_array, axis=0, keepdims=True)


def normalize_flows(
    flowdata_for_phases: dict[str, list[FlowData]],
    normalization_parameters: NormalizationParameters,
) -> dict[str, list[FlowData]]:
    """
    Normalize the flow data using the shift and scale values from the normalization parameters.

    Args:
        flow_data: The flow data to normaalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (shift and scale).

    Returns:
        dict[str, list[FlowData]]: The normalized data.
    """

    normalized_flowdata = {}
    for phase, flowdata_per_phase in flowdata_for_phases.items():
        flowdata_array = np.array([flow.flowrate for flow in flowdata_per_phase])
        normalized_flow_array = norm_to_standard(
            array=flowdata_array,
            mean=normalization_parameters.flow_shift[phase],
            std=normalization_parameters.flow_scale[phase],
        )
        normalized_flowdata[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=flowdata.timestamp,
                flowrate=normalized_flow_array[idx],
                outlier_score=flowdata.outlier_score,
                source_file=flowdata.source_file,
            )
            for idx, flowdata in enumerate(flowdata_per_phase)
        ]
    return normalized_flowdata


def denormalize_flows(
    phase: str,
    flow: Union[float, np.ndarray],
    normalization_parameters: NormalizationParameters,
) -> Union[float, np.ndarray]:
    """
    Denormalize the flow data using the shift and scale values from the normalization parameters.

    Args:
        phase: The phase for which to denormalize the data.
        flow: The normalized flow data to denormalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (shift and scale).
    Returns:
        Union[float, np.ndarray]: The denormalized flow
    """

    denormalized_flow = denorm_from_standard(
        array=flow,
        mean=normalization_parameters.flow_shift[phase],
        std=normalization_parameters.flow_scale[phase],
    )
    # denormalize_flows can be called with single float or array, so we need to handle both cases
    # otherwise output parquet files will have list[float] instead of float values for flowrate
    if isinstance(flow, float) and isinstance(denormalized_flow, np.ndarray):
        return denormalized_flow[0]
    else:
        return denormalized_flow


def normalize_embeddings(
    embeddings: list[Embedding],
    normalization_parameters: NormalizationParameters,
) -> list[Embedding]:
    """
    Normalize the embedding data using the shift and scale values from the normalization parameters.

    Args:
        embeddings: The embedding data to normalize.
        normalization_parameters: NormalizationParameters object containing the
            normalization parameters (shift and scale).

    Returns:
        list[Embedding]: The normalized data.
    """

    embedding_array = np.array([embedding.embedding_data for embedding in embeddings])
    embedding_array = norm_to_standard(
        array=embedding_array,
        mean=normalization_parameters.embedding_shift,
        std=normalization_parameters.embedding_scale,
    )
    embedding_array[:, normalization_parameters.embedding_clip_idx] = 0.0
    embedding_array = np.nan_to_num(embedding_array, nan=0.0)

    normalized_embeddings = [
        Embedding(
            timestamp=embedding.timestamp,
            embedding_data=embedding_array[idx],
            source_file=embedding.source_file,
        )
        for idx, embedding in enumerate(embeddings)
    ]

    return normalized_embeddings
