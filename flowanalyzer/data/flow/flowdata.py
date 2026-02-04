"""This module contains the FlowData class and functions to save flow estimations."""

import logging
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames


# TODO (André): Eventually replace this by a schema and
# capture the entire dataset instead of a point.
class FlowData(BaseModel):
    """
    Class to hold flow data of a phase.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    phase_name: Literal["gas", "water", "oil", "liquid"] = Field(
        ...,
        description="Name of the phase",
    )
    timestamp: float = Field(..., description="Timestamp")
    flowrate: float = Field(..., description="Flow rate")
    source_file: DataFile | None = Field(
        None, description="DataFile object representing the source file"
    )
    outlier_score: float = Field(
        0.0,
        description=(
            "Outlier flag for the flow rate."
            " Smaller than 0 if embedding was not represented in training set"
        ),
    )
    segment: int | None = Field(
        None,
        description="Segment ID the flow data point belongs to, -1 if input data was not segmented",
    )


def save_flowdata_to_files(
    data_storage: DataStorage,
    multiphase_flowdata: dict[Literal["gas", "water", "oil", "liquid"], list[FlowData]],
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
) -> list[FlowData]:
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
        segment_ids = df.get("segment", pd.Series([-1] * len(df))).to_numpy()

        flowdata = [
            FlowData(
                phase_name=phase,
                timestamp=timestamps[idx],
                flowrate=flowrates[idx],
                source_file=flowdata_file,
                outlier_score=outlier_scores[idx],
                segment=segment_ids[idx],
            )
            for idx in range(len(timestamps))
        ]

    return flowdata
