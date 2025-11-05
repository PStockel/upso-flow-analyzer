"""This module contains the FlowData class and functions to save flow estimations."""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames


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


def save_flowdata_to_files(
    data_storage: DataStorage,
    multiphase_flowdata: dict[str, list[FlowData]],
    filename: str,
    logger: logging.Logger,
    job_name: str = "",
):
    """
    Save list of flowdata objects to a parquet file.

    Args:
        data_storage: DataStorage instance to save the file.
        multiphase_flowdata: Dictionary containing List with FlowData objects for each phase.
        filename (str): Name of the output parquet file.
        logger: Logger instance for warnings and infos
        job_name (str): Name of the Dagster job to store the flow data in.
    """
    for phase, flowdata_list in multiphase_flowdata.items():
        filepath = Path(*[job_name, Dirnames.flows, f"{phase}_{filename}"]).with_suffix(".parquet")

        df = pd.DataFrame(
            {
                "timestamp": [flowdata.timestamp for flowdata in flowdata_list],
                "flowrate": [flowdata.flowrate for flowdata in flowdata_list],
                "outlier_score": [flowdata.outlier_score for flowdata in flowdata_list],
            }
        )
        with data_storage.open_write_stream(filepath) as file:
            df.to_parquet(file, index=False)

        logger.info(f"Saving Flowdata objects to {filepath}")


def load_flowdata_from_file(
    data_storage: DataStorage,
    flowdata_file: DataFile,
) -> dict[str, list[FlowData]]:
    """
    Load flowdata from a parquet file.

    Args:
        data_storage: DataStorage instance to read the file.
        flowdata_file: Path to the flowdata file.

    Returns:
        list[FlowData]: List of FlowData objects loaded from the file.
    """

    flowdata = dict()

    phase = flowdata_file.filename.split("_")[0]

    with data_storage.get(flowdata_file.filepath) as file:
        df = pd.read_parquet(file)
        timestamps = df["timestamp"].to_numpy()
        flowrates = df["flowrate"].to_numpy()
        outlier_scores = df["outlier_score"].to_numpy()

        flowdata = [
            FlowData(
                phase_name=phase,
                timestamp=timestamps[idx],
                flowrate=flowrates[idx],
                source_file=flowdata_file,
                outlier_score=outlier_scores[idx],
            )
            for idx in range(len(timestamps))
        ]

    return flowdata
