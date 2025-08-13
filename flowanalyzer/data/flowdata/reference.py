"""This module contains functions to load reference data from files."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.datastorage.datastoragebase import DataStorage


def load_cleaned_reference_from_file(  # noqa: PLR0913
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    logger: logging.Logger,
    sub_directory: str | Path = "",
) -> dict[str, list[FlowData]]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.

    Returns:
        dict[str, FlowData]: Dictionary containing FlowData objects for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """

    reference_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=".csv",
        logger=logger,
    )

    separator_data = get_separator_data_in_timerange(
        data_storage=data_storage,
        reference_files=reference_files,
        start_time=time_of_first_measurement,
        stop_time=time_of_last_measurement,
    )

    return separator_data


def get_separator_data_in_timerange(
    data_storage: DataStorage, reference_files: list[DataFile], start_time: float, stop_time: float
) -> dict[str, list[FlowData]]:
    """
    Get the reference phase data in a specified time range.
    This function reads the reference files and extracts the flow data for each phase
    within the specified time range.
    Args:
        data_storage (DataStorage): Data storage object to access the files.
        reference_files (List[DataFile]): List of reference files to read.
        start_time (float): Start time for filtering the data (unix).
        stop_time (float): End time for filtering the data (unix).

    Returns:
        dict[str, FlowData]: Dictionary containing FlowData objects for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """
    reference_timestamps = {}
    references = {}
    for reference_file in reference_files:
        phase = reference_file.filename.split(".")[-2].split("_")[-1]
        with data_storage.get(reference_file.filepath) as file:
            separator_data = pd.read_csv(file)
            reference_timestamps[phase] = (
                separator_data["Timestamp unix [s]"].to_numpy().astype(float)
            )

            references[phase] = separator_data[phase + "_volume"].to_numpy()
    separator_data = {}
    for phase, phase_timestamps in reference_timestamps.items():
        timestamps = np.array(phase_timestamps)[
            (phase_timestamps >= start_time) & (phase_timestamps < stop_time)
        ]
        flowrates = np.array(references[phase])[
            (phase_timestamps >= start_time) & (phase_timestamps < stop_time)
        ]
        separator_data[phase] = []
        for idx in range(len(timestamps)):
            separator_data[phase].append(
                FlowData(
                    phase_name=phase,
                    timestamp=timestamps[idx],
                    flowrate=flowrates[idx],
                )
            )
    return separator_data
