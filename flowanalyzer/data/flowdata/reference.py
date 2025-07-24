"""This module contains functions to load reference data from files."""

import glob
import os

import numpy as np
import pandas as pd

from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.locations import get_data_path


def load_cleaned_reference_from_file(
    file_pattern: str, time_of_first_measurement: float, time_of_last_measurement: float
) -> dict[str, FlowData]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
    Returns:
        list[np.ndarray]: List of target values.
    """

    time_of_first_measurement

    reference_filenames = glob.glob(
        os.path.join(get_data_path(), Dirnames.reference_cleaned, "*" + file_pattern + "*.csv"),
        recursive=True,
    )

    reference_timestamps = {}
    references = {}
    for reference_filename in reference_filenames:
        phase = reference_filename.split(".")[-2].split("_")[-1]
        with open(reference_filename, "rb") as csv_file:
            separator_data = pd.read_csv(csv_file)
            reference_timestamps[phase] = (
                separator_data["Timestamp unix [s]"].to_numpy().astype(float)
            )

            references[phase] = separator_data[phase + "_volume"].to_numpy()

    separator_data = {}
    for phase, phase_timestamps in reference_timestamps.items():
        separator_data[phase] = FlowData(
            timestamps=np.array(phase_timestamps)[
                (phase_timestamps >= time_of_first_measurement)
                & (phase_timestamps < time_of_last_measurement)
            ],
            flowrates=np.array(references[phase])[
                (phase_timestamps >= time_of_first_measurement)
                & (phase_timestamps < time_of_last_measurement)
            ],
        )

    return separator_data
