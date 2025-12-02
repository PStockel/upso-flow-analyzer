"""This module provides functionality for normalizing and de-normalizing flow data"""

from pathlib import Path
from typing import Optional, Union

import numpy as np

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.utils.arrayutils import denorm_from_standard, norm_to_standard
from flowanalyzer.utils.filenames import Dirnames, Filenames


class FlowNormalizationParameters:
    """
    Class to hold normalization parameters for flow data, supporting multiple phases.
    """

    flow_shift: dict[str, np.ndarray]
    flow_scale: dict[str, np.ndarray]
    scale_metric: str

    def __init__(
        self,
        flow_shift: Optional[dict[str, Union[np.ndarray, float]]] = None,
        flow_scale: Optional[dict[str, Union[np.ndarray, float]]] = None,
        scale_metric: str = "std",
    ):
        """
        Initialize the FlowNormalizationParameters instance.

        Args:
            flow_shift: Shift value (e.g., mean or median) for flow normalization,
                as a dict of NumPy arrays or floats per phase. Default empty dict.
            flow_scale: Scale value (e.g., std or iqr) for flow normalization,
                as a dict of NumPy arrays or floats per phase. Default empty dict.
            scale_metric: Define which metric should be used for scaling the flow.
                Can be either 'std' (standart deviation) or 'iqr' (interquartile
                range)
        """

        self.flow_shift = flow_shift if flow_shift is not None else {}
        self.flow_scale = flow_scale if flow_scale is not None else {}
        self.scale_metric = scale_metric

    @classmethod
    def get_file_path(cls, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper class method to get the common save/load file path.
        File path is defined as subdir/Dirnames.parameters/Filenames.normalization_parameters_flow.

        Args:
            subdir: Subdirectory where the parameters should be saved or loaded from.
        Returns:
            Path to the file path for the normalization parameters.
        """
        # Using a distinct filename for flow parameters
        return Path(
            *[
                subdir,
                Dirnames.parameters,
                Filenames.normalization_parameters_flow,
            ]
        )

    def as_dict(self) -> dict:
        """
        Convert the FlowNormalizationParameters instance to a dictionary.
        """
        return {
            "flow_shift": self.flow_shift,
            "flow_scale": self.flow_scale,
            "scale_metric": self.scale_metric,
        }

    def update(self, flowdata_for_phases: dict[str, list[FlowData]]):
        """
        Fit the normalization parameters for each phase based on the provided flow data.

        Args:
            flowdata_for_phases: Dictionary of FlowData lists to use for fitting, keyed by phase.
        """
        for phase, flowdata_per_phase in flowdata_for_phases.items():
            flow_array = np.array([flowdata.flowrate for flowdata in flowdata_per_phase])
            if self.scale_metric == "iqr":
                self.flow_shift[phase] = np.median(flow_array, axis=0, keepdims=True)
                self.flow_scale[phase] = np.percentile(
                    flow_array, 75, axis=0, keepdims=True
                ) - np.percentile(flow_array, 25, axis=0, keepdims=True)
            elif self.scale_metric == "std":
                self.flow_shift[phase] = np.mean(flow_array, axis=0, keepdims=True)
                self.flow_scale[phase] = np.std(flow_array, axis=0, keepdims=True)
            else:
                raise ValueError(
                    f"'scale_metric' must be either 'std' or 'iqr. Got {self.scale_metric=}"
                )


def normalize_flows(
    flowdata_for_phases: dict[str, list[FlowData]],
    normalization_parameters: FlowNormalizationParameters,
) -> dict[str, list[FlowData]]:
    """
    Normalize the flow data using the shift and scale values from the normalization parameters.

    Args:
        flowdata_for_phases: The flow data to normalize.
        normalization_parameters: FlowNormalizationParameters object containing the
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
    normalization_parameters: FlowNormalizationParameters,
) -> Union[float, np.ndarray]:
    """
    Denormalize the flow data using the shift and scale values from the normalization parameters.

    Args:
        phase: The phase for which to denormalize the data.
        flow: The normalized flow data to denormalize.
        normalization_parameters: FlowNormalizationParameters object containing the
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
