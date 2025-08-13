"""This module contains the FlowData class and functions to save flow estimations."""

import io
import logging
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames


class FlowData:
    """
    Class to hold flow data of a phase.
    """

    phase: str
    timestamps: np.ndarray
    flowrates: np.ndarray

    def __init__(self, phase_name: str, timestamps: np.ndarray, flowrates: np.ndarray):
        """
        Initialize the FlowData object with timestamps and flow rates.

        Args:
            phase_name (str): Name of the phase (e.g., "gas", "water", "oil, "liquid").
            timestamps (np.ndarray): Array of timestamps.
            flowrates (np.ndarray): Array of flow rates.
        """
        self.phase = phase_name
        self.timestamps = timestamps
        self.flowrates = flowrates

    @staticmethod
    def _get_file_path(phase_name: str, subdir: Optional[str | Path] = "") -> Path:
        """
        Helper method to get the common save/load file path.
        File path is defined as subdir/Dirnames.autocalibration/phase_str_estimations.hdf5.

        Args:
            phase_name (str): Name of the phase (e.g., "gas", "water", "oil").
            subdir: Subdirectory where the flow data should be saved or loaded from.
                    E.G. Job_name of dagster run. Optional defaults to empty string.
        Returns:
            Path to the file path for the flow data.
        """
        # TODO: is 'estimations' the right word here?
        return Path(*[subdir, Dirnames.autocalibration, f"{phase_name}_estimations.hdf5"])

    def save(
        self,
        data_storage: DataStorage,
        subdir: Optional[str | Path] = "",
        logger: Optional[logging.Logger] = None,
    ):
        """
        Save the flow estimations to a file.

        Args:
            data_storage (DataStorage): Data storage instance to save the flow data.
            subdir (Optional[str | Path]): Subdirectory where the flow data should be saved.
                        E.G. Job_name of dagster run. Optional defaults to empty string.
            logger (Optional[logging.Logger]): Logger instance for logging information.
        """
        filepath = self._get_file_path(subdir=subdir, phase_name=self.phase)
        with io.BytesIO() as buffer:
            with h5py.File(buffer, "w") as file:
                file.create_dataset("flow_estimations", data=self.flowrates)
                file.create_dataset("timestamps", data=self.timestamps)
            buffer.seek(0)
            data_storage.mkdir(Path(filepath).parent, exist_ok=True)
            data_storage.put(filepath, buffer)
        if logger:
            logger.info(f"flow data for phase '{self.phase}' saved to: {filepath}")
