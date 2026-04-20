"""This module provides functionality for normalizing and de-normalizing flow data"""

import logging
from pathlib import Path

import numpy as np

from flowanalyzer.data.baseparameters import BaseParameters
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.utils.arrayutils import denorm_from_standard, norm_to_standard
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.schema import Phase


class FlowNormalizationParams(BaseParameters):
    """
    Class to hold normalization parameters for flow data, supporting multiple phases.
    """

    flow_shift: dict[str, np.ndarray]
    flow_scale: dict[str, np.ndarray]
    phase_cnts: dict[str, int]
    scale_metric: str

    def __init__(
        self,
        total_data_seen: int = 0,
        flow_shift: dict[str, np.ndarray | float] | None = None,
        flow_scale: dict[str, np.ndarray | float] | None = None,
        phase_cnts: dict[str, int] | None = None,
        scale_metric: str = "std",
    ):
        """
        Initialize the FlowNormalizationParams instance.

        Args:
            total_data_seen: Total amount of data seen for these parameters
            flow_shift: Shift value (e.g., mean or median) for flow normalization,
                as a dict of NumPy arrays or floats per phase. Default empty dict.
            flow_scale: Scale value (e.g., std or iqr) for flow normalization,
                as a dict of NumPy arrays or floats per phase. Default empty dict.
            phase_cnts: Count of data points seen per phase, as a dict. Default empty dict.
            scale_metric: Define which metric should be used for scaling the flow.
                Can be either 'std' (standart deviation) or 'iqr' (interquartile
                range)
        """
        super().__init__(total_data_seen=total_data_seen)
        self.flow_shift = flow_shift if flow_shift is not None else {}
        self.flow_scale = flow_scale if flow_scale is not None else {}
        self.phase_cnts = phase_cnts if phase_cnts is not None else {}
        self.scale_metric = scale_metric

    @classmethod
    def get_file_path(cls, subdir: str | Path = "") -> Path:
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
            ],
        )

    def as_dict(self) -> dict:
        """
        Convert the FlowNormalizationParams instance to a dictionary.

        Returns:
            dict: Dictionary representation of the FlowNormalizationParams.
        """
        return {
            **super().as_dict(),
            "flow_shift": self.flow_shift,
            "flow_scale": self.flow_scale,
            "scale_metric": self.scale_metric,
            "phase_cnts": self.phase_cnts,
        }

    def update(
        self, data: dict[str, list[FlowData]], logger: logging.Logger | None = None, **kwargs
    ) -> None:
        """
        Fit the normalization parameters for each phase based on the provided flow data.

        Args:
            data: Dictionary of FlowData lists to use for fitting, keyed by phase.
            logger: Optional logger for logging information during the update process.
            **kwargs: Additional keyword arguments (not used here).
        Raises:
            ValueError: If 'scale_metric' is not 'std' or 'iqr'.
        """
        for phase, flowdata_per_phase in data.items():
            flow_array = np.array([flowdata.flowrate for flowdata in flowdata_per_phase])
            phase_flowrate_cnt = len(flow_array)
            if self.scale_metric == "iqr":
                flow_shift = np.median(flow_array, axis=0, keepdims=True)
                flow_scale = np.percentile(
                    flow_array,
                    75,
                    axis=0,
                    keepdims=True,
                ) - np.percentile(flow_array, 25, axis=0, keepdims=True)
            elif self.scale_metric == "std":
                flow_shift = np.mean(flow_array, axis=0, keepdims=True)
                flow_scale = np.std(flow_array, axis=0, keepdims=True)
            else:
                raise ValueError(
                    f"'scale_metric' must be either 'std' or 'iqr. Got {self.scale_metric=}",
                )

            self._update_historical_data(
                phase=phase,
                flow_shift=flow_shift,
                flow_scale=flow_scale,
                phase_flowrate_cnt=phase_flowrate_cnt,
            )

        self.total_data_seen += min([len(v) for v in data.values()])
        self.validate()

        log_msg = (
            f"{self.__class__.__name__} updated by {len(data)} flows. "
            f"Total data seen: {self.total_data_seen}."
        )
        logger.info(log_msg) if logger else print(log_msg)

    def _update_historical_data(
        self, phase: str, flow_shift: np.floating, flow_scale: np.floating, phase_flowrate_cnt: int
    ):
        """
        Update normalization parameters with historical data for a specific phase.

        Args:
            phase [str]: The phase for which to update the parameters.
            flow_shift [np.floating]: The new shift value to incorporate.
            flow_scale [np.floating]: The new scale value to incorporate.
            phase_flowrate_cnt [int]: The count of current data points to incorporate.
        """
        if self.total_data_seen == 0:
            self.flow_shift[phase] = flow_shift
            self.flow_scale[phase] = flow_scale
            self.phase_cnts[phase] = phase_flowrate_cnt
        else:
            total_cnt = self.phase_cnts[phase] + phase_flowrate_cnt
            self.flow_shift[phase] = self.flow_shift[phase] * (
                self.phase_cnts[phase] / total_cnt
            ) + flow_shift * (phase_flowrate_cnt / total_cnt)
            self.flow_scale[phase] = self.flow_scale[phase] * (
                self.phase_cnts[phase] / total_cnt
            ) + flow_scale * (phase_flowrate_cnt / total_cnt)
            self.phase_cnts[phase] = total_cnt

    def validate(self) -> bool:
        """
        Validate the normalization parameters.

        Returns:
            bool: True if all parameters are valid

        Raises:
            ValueError: If any validation check fails
        """
        if self.scale_metric not in {"std", "iqr"}:
            raise ValueError(
                f"scale_metric for {self.__class__.__name__} "
                f"must be 'std' or 'iqr', got {self.scale_metric}",
            )

        # reuse basic checks for data quality and state consistency
        super().validate()

        # ensure matching keys between shift and scale
        if set(self.flow_shift.keys()) != set(self.flow_scale.keys()):
            raise ValueError(
                f"Phase keys must match between flow_shift and flow_scale. "
                f"flow_shift keys: {set(self.flow_shift.keys())}, "
                f"flow_scale keys: {set(self.flow_scale.keys())}",
            )
        # Check for unexpected phase keys
        if any(key not in Phase.list_all() for key in self.flow_shift.keys()):
            raise ValueError(
                f"Unexpected phase keys found in {self.__class__.__name__}. "
                f"Expected keys: {Phase.list_all()}, "
                f"Got: {set(self.flow_shift.keys())}",
            )

        self._validate_phases()
        self._validate_state_consistency(skip_keys=["scale_metric"])
        self._validate_data_quality(skip_keys=["scale_metric"])

        return True

    def _validate_phases(self) -> None:
        """
        Validate normalization parameters for each phase.
        Raises:
            ValueError: If any validation check fails
        """
        # Phase-specific checks
        for phase in self.flow_shift.keys():
            shift_val = self.flow_shift[phase]
            scale_val = self.flow_scale[phase]

            # Type consistency
            if type(self.flow_shift[phase]) is not type(self.flow_scale[phase]):
                raise ValueError(
                    f"Type mismatch for phase '{phase}': "
                    f"flow_shift is {type(shift_val).__name__}, "
                    f"flow_scale is {type(scale_val).__name__}",
                )

            if not isinstance(shift_val, np.ndarray):
                raise ValueError(
                    f"{self.__class__.__name__} attributes flow_shift "
                    f"and flow_scale must be a "
                    f"NumPy array for phase '{phase}'. ",
                )
            else:
                # Shape consistency
                if shift_val.shape != scale_val.shape:
                    raise ValueError(
                        f"Shape mismatch for phase '{phase}': "
                        f"flow_shift shape {shift_val.shape}, "
                        f"flow_scale shape {scale_val.shape}",
                    )

                # Finite values check
                combined_array = np.concatenate([shift_val.flatten(), scale_val.flatten()])
                if not np.all(np.isfinite(combined_array)):
                    raise ValueError(
                        f"Non-finite values found in normalization parameters for phase '{phase}'",
                    )

                # Scale validation
                if self.scale_metric == "std" and not np.all(scale_val > 0):
                    raise ValueError(
                        f"Standard deviation must be positive for phase '{phase}' "
                        f"when scale_metric is 'std'",
                    )
                elif self.scale_metric == "iqr" and not np.all(scale_val >= 0):
                    raise ValueError(
                        f"IQR values must be non-negative for phase '{phase}' "
                        f"when scale_metric is 'iqr'",
                    )

    def apply(
        self, data: dict[str, list[FlowData]], logger: logging.Logger | None = None
    ) -> dict[str, list[FlowData]]:
        """
        Apply flow data normalization to a given set of flow data for all phases.

        Args:
            data: Dictionary of FlowData lists to apply normalization to
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            dict[str, list[FlowData]]: Normalized flow data
                applied.
        """

        self.validate()

        normalized_flowdata = {}
        for phase, flowdata in data.items():
            normalized_flowdata[phase] = self._apply_normalization(
                phase=phase,
                flowdata_for_phase=flowdata,
            )
        return normalized_flowdata

    def _apply_normalization(
        self,
        phase: str,
        flowdata_for_phase: list[FlowData],
    ) -> list[FlowData]:
        """
        Normalize the flow data using the shift and scale values from the normalization parameters.

        Args:
            flowdata_for_phase: The flow data to normalize.
            phase: The phase for which to normalize the data.
        Returns:
            list[FlowData]: The normalized data.
        """

        flowdata_array = np.array([flow.flowrate for flow in flowdata_for_phase])
        normalized_flow_array = norm_to_standard(
            array=flowdata_array,
            mean=self.flow_shift[phase],
            std=self.flow_scale[phase],
        )
        normalized_flowdata = [
            FlowData(
                phase_name=phase,
                timestamp=flowdata.timestamp,
                flowrate=normalized_flow_array[idx],
                outlier_score=flowdata.outlier_score,
                source_file=flowdata.source_file,
                unit=flowdata.unit,
            )
            for idx, flowdata in enumerate(flowdata_for_phase)
        ]
        return normalized_flowdata

    def apply_denormalization(
        self,
        flowdata: dict[str, list[FlowData]],
        logger: logging.Logger | None = None,
    ) -> dict[str, list[FlowData]]:
        """
        Denormalize the flow data using the shift and scale values from the normalization
        parameters.

        Args:
            flowdata: The normalized flow data to denormalize.
            logger: A logger object to use for logging messages. Optional defaults to None.
        Returns:
            dict[str, list[FlowData]]: The denormalized flow data
        """

        denormalized_flowdata = {}
        for phase, phase_flowdata in flowdata.items():
            flowrates = np.array([flow.flowrate for flow in phase_flowdata])
            denormalized_flowrates = denorm_from_standard(
                array=flowrates,
                mean=self.flow_shift[phase],
                std=self.flow_scale[phase],
            )
            denormalized_flowdata[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=flow.timestamp,
                    flowrate=denormalized_flowrates[idx],
                    outlier_score=flow.outlier_score,
                    source_file=flow.source_file,
                    unit=flow.unit,
                )
                for idx, flow in enumerate(phase_flowdata)
            ]

        return denormalized_flowdata
