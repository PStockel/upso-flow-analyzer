"""This module contains the FlowData class and functions to save flow estimations."""

import os

import h5py
import numpy as np

from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


class FlowData:
    """
    Class to hold flow data for different phases.
    """

    timestamps: np.ndarray
    flowrates: np.ndarray

    def __init__(self, timestamps: np.ndarray, flowrates: np.ndarray):
        """
        Initialize the FlowData object with timestamps and flow rates.

        Args:
            timestamp (np.ndarray): Array of timestamps.
            flow_rate (np.ndarray): Array of flow rates.
        """
        self.timestamps = timestamps
        self.flowrates = flowrates


def save_flow_estimations(estimations: FlowData, phase_str: str) -> None:
    """
    Save the flow estimations to a file.

    Args:
        estimations (list[TargetData]): List of flow estimations.
        phase_str (str): Phase string to identify the type of flow (e.g., "gas", "water", "oil").
    """

    output_file = os.path.join(
        get_data_path(), Dirnames.autocalibration, phase_str + "_estimations.hdf5"
    )
    with open(output_file, "wb") as f:
        with h5py.File(f, "w") as file:
            file.create_dataset("flow_estimations", data=estimations.flowrates)
            file.create_dataset("timestamps", data=estimations.timestamps)
