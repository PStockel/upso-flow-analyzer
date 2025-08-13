"""This module contains the FlowData class and functions to save flow estimations."""

import io
import logging
from pathlib import Path
from typing import Optional

from git import Repo
import h5py
import numpy as np
from torch import embedding

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.data.file import DataFile

class FlowData:
    """
    Class to hold flow data for different phases.
    """

    phase: str
    timestamp: np.ndarray
    flowrate: np.ndarray

    def __init__(self, phase_name: str, timestamp: np.ndarray, flowrate: np.ndarray, scr_file: DataFile = None):
        """
        Initialize the FlowData object with timestamps and flow rates.

        Args:
            phase_name (str): Name of the phase (e.g., "gas", "water", "oil, "liquid").
            timestamps (np.ndarray): Array of timestamps.
            flowrates (np.ndarray): Array of flow rates.
        """
        self.phase = phase_name
        self.timestamp = timestamp
        self.flowrate = flowrate
        self.scr_file =scr_file


def get_flowdata_in_time(
    embeddings: list[FlowData], start_time: int, end_time: int | None
) -> list[FlowData]:
    """
    Get the Flowdata objects from a given time range. If end_time is None, it will return all
    FlowData from the start_time to the end of the list.

    Args:
        flowdata (list[FlowData]): List of FlowData objects.
        start_time (int): Start time in seconds.
        end_time (int | None): End time in seconds.
            If None, it will return all FlowData from start_time to the end.

    Returns:
        list[FlowData]: List of FlowData objects within the specified time range.
    """
    if end_time:
        flowdata_in_file = [
            flowdata for flowdata in embeddings if start_time <= flowdata.timestamp < end_time
        ]
    else:
        flowdata_in_file = [
            flowdata for flowdata in embeddings if start_time <= flowdata.timestamp
        ]
    return flowdata_in_file


def save_flowdata_to_hdf5(  
    data_storage: DataStorage,
    multiphase_flowdata: dict[str,list[FlowData]],
    filename: str,
    logger: logging.Logger,
    run_id: str = "",
    job_name: str = "",
):
    """
    Save list of Embedding objects to an HDF5 file.

    Args:
        data_storage: DataStorage instance to save the file.
        multiphase_flowdata: Dictionary containing List with FlowData objects for each phase.
        filename (str): Name of the output HDF5 file.
        logger: Logger instance for warnings and infos
        run_id (str): ID of the Dagster run.
        job_name (str): Name of the Dagster job to store the flow data in.
    """

    filepath = Path(*[job_name, Dirnames.embedding, filename])

    with io.BytesIO() as file:
        with h5py.File(file, "w") as h5file:

            data_group_in_hdf5 = h5file.create_group("data")
            for phase, flowdata_list in multiphase_flowdata.items():

                phase_group_in_hdf5 = data_group_in_hdf5.create_group(phase)
                timestamps = np.array([flowdata.timestamp for flowdata in flowdata_list])
                flowrates = np.array([flowdata.flowrate for flowdata in flowdata_list])

                phase_group_in_hdf5 .create_dataset("flowrates", data=flowrates)
                phase_group_in_hdf5 .create_dataset("timestamps", data=timestamps)


            config_grp = h5file.create_group("config")

            commit_hash = Repo(".").head.commit.hexsha[:7]

            config_grp.create_dataset("commit_hash", data=commit_hash)
            config_grp.create_dataset("dagster_run_id", data=run_id)
        file.seek(0)
        data_storage.mkdir(Path(filepath).parent, exist_ok=True)
        data_storage.put(filepath, file)

    logger.info(f"Saving {len(multiphase_flowdata)} Embedding objects to {filepath}")


def load_flowdata_from_file(
    data_storage: DataStorage, flowdata_file: DataFile
) -> dict[str, list[FlowData]]:
    """
    Load embeddings from a file.

    Args:
        data_storage: DataStorage instance to read the file.
        embedding_file: Path to the embedding file.

    Returns:
        list[Embedding]: List of Embedding objects loaded from the file.
    """

    flowdata = dict()

    with data_storage.get(flowdata_file.filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for phase, group in data_group_in_hdf5.items():
                timestamps = group["timestamps"][:]
                flowrates = group["flowrates"][:]
                flowdata[phase] = []
                for idx in range(len(timestamps)):
                    flowdata[phase].append(
                        FlowData(
                            timestamp=timestamps[idx], flowrate=flowrates[idx], scr_file=flowdata_file
                        )
                    )

    return flowdata
