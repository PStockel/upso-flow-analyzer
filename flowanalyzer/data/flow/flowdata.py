"""This module contains the FlowData class and functions to save flow estimations."""

import io
import logging
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from git import Repo

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage


class FlowData:
    """
    Class to hold flow data of a phase.
    """

    phase: str
    timestamp: float
    flowrate: float
    source_file: DataFile | None
    outlier_score: float

    def __init__(
        self,
        phase_name: str,
        timestamp: float,
        flowrate: float,
        outlier_score: Optional[float] = 0.0,
        source_file: Optional[DataFile] = None,
    ):
        """
        Initialize the FlowData object with timestamps and flow rates.

        Args:
            phase_name (str): Name of the phase (e.g., "gas", "water", "oil, "liquid").
            timestamp (float): timestamp.
            flowrate (float): flow rate.
            outlier_flag (float, optional): Outlier flag for the flow rate. Defaults to 0.0.
                    smaller 0 if embedding was not represented in training set.
            source_file (DataFile, optional): DataFile object representing the source file.
        """
        self.phase = phase_name
        self.timestamp = timestamp
        self.flowrate = flowrate
        self.source_file = source_file
        self.outlier_score = outlier_score


def save_flowdata_to_hdf5(  # noqa: PLR0913
    data_storage: DataStorage,
    multiphase_flowdata: dict[str, list[FlowData]],
    filename: str,
    logger: logging.Logger,
    run_id: str = "",
    job_name: str = "",
):
    """
    Save list of flowdata objects to an HDF5 file.

    Args:
        data_storage: DataStorage instance to save the file.
        multiphase_flowdata: Dictionary containing List with FlowData objects for each phase.
        filename (str): Name of the output HDF5 file.
        logger: Logger instance for warnings and infos
        run_id (str): ID of the Dagster run.
        job_name (str): Name of the Dagster job to store the flow data in.
    """

    filepath = Path(*[job_name, filename])

    with io.BytesIO() as file:
        with h5py.File(file, "w") as h5file:
            data_group_in_hdf5 = h5file.create_group("data")
            for phase, flowdata_list in multiphase_flowdata.items():
                phase_group_in_hdf5 = data_group_in_hdf5.create_group(phase)
                timestamps = np.array([flowdata.timestamp for flowdata in flowdata_list])
                flowrates = np.array([flowdata.flowrate for flowdata in flowdata_list])
                outlier_scores = np.array([flowdata.outlier_score for flowdata in flowdata_list])

                phase_group_in_hdf5.create_dataset("flowrates", data=flowrates)
                phase_group_in_hdf5.create_dataset("timestamps", data=timestamps)
                phase_group_in_hdf5.create_dataset("outlier_scores", data=outlier_scores)

            config_grp = h5file.create_group("config")

            image_name = os.getenv("DAGSTER_CURRENT_IMAGE", None)
            config_grp.create_dataset(
                "code_version",
                data=image_name if image_name else Repo(".").head.commit.hexsha[:7],
            )
            config_grp.create_dataset("dagster_run_id", data=run_id)
        file.seek(0)
        data_storage.put(filepath, file)

    logger.info(f"Saving Flowdata objects to {filepath}")


def load_flowdata_from_file(
    data_storage: DataStorage,
    flowdata_file: DataFile,
) -> dict[str, list[FlowData]]:
    """
    Load flowdata from a file.

    Args:
        data_storage: DataStorage instance to read the file.
        flowdata_file: Path to the flowdata file.

    Returns:
        list[FlowData]: List of FlowData objects loaded from the file.
    """

    flowdata = dict()

    with data_storage.get(flowdata_file.filepath) as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for phase, group in data_group_in_hdf5.items():
                timestamps = group["timestamps"][:]
                flowrates = group["flowrates"][:]
                if "outlier_scores" in group:
                    outlier_scores = group["outlier_scores"][:]
                else:
                    outlier_scores = np.zeros_like(timestamps, dtype=np.float16)
                flowdata[phase] = []
                for idx in range(len(timestamps)):
                    flowdata[phase].append(
                        FlowData(
                            phase_name=phase,
                            timestamp=timestamps[idx],
                            flowrate=flowrates[idx],
                            source_file=flowdata_file,
                            outlier_score=outlier_scores[idx],
                        ),
                    )

    return flowdata
