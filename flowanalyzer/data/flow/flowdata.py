"""This module contains the FlowData class and functions to save flow estimations."""

import logging
import math
from pathlib import Path
from typing import Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    well_id: str | None = Field(
        None, description="Well ID associated with the flow data, if available"
    )
    unit: str | None = Field(None, description="Unit of the flow rate, e.g., 'm3/h'")
    segment: int | None = Field(
        None, description="Segment ID for the flow data point, if applicable"
    )
    outlier_score: float = Field(
        0.0,
        description=(
            "Outlier flag for the flow rate."
            " Smaller than 0 if embedding was not represented in training set"
        ),
    )

    @field_validator("flowrate")
    @classmethod
    def validate_flowrate_is_finite(cls, flowrate: float) -> float:
        """Ensure flowrate is a valid finite number (not NaN or infinite)."""
        if math.isnan(flowrate) or math.isinf(flowrate):
            raise ValueError(f"Flowrate must be a finite number, got {flowrate}")
        return flowrate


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

        df = pl.DataFrame(
            {
                "timestamp": [flowdata.timestamp for flowdata in flowdata_list],
                "flowrate": [flowdata.flowrate for flowdata in flowdata_list],
                "outlier_score": [flowdata.outlier_score for flowdata in flowdata_list],
                "unit": [flowdata.unit for flowdata in flowdata_list],
            }
        )
        with data_storage.open_write_stream(filepath) as file:
            df.write_parquet(file)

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
        df = pl.read_parquet(file)
        timestamps = df["timestamp"].to_numpy()
        flowrates = df["flowrate"].to_numpy()
        outlier_scores = df["outlier_score"].to_numpy()
        units = df["unit"]

        flowdata = [
            FlowData(
                phase_name=phase,
                timestamp=timestamps[idx],
                flowrate=flowrates[idx],
                source_file=flowdata_file,
                outlier_score=outlier_scores[idx],
                unit=units[idx],
            )
            for idx in range(len(timestamps))
        ]

    return flowdata


def load_flowregime_data_from_storage(
    metric: str, regime: str, output_storage: DataStorage
) -> pl.DataFrame:
    """
    Load the flowregime data from .parquet files and returns a polars dataframe.

    Args:
        metric: String that describes the metric. Can either be 'flow_stability',
            'liquid_coverage', 'roll_min_of_ds', 'roll_max_of_ds', 'roll_mean_of_ds',
            'roll_max_of_ds', or 'roll_std_of_ds'.
        regime: String that describes the flow regime. Can either be 'slug_regime',
            'slowslug_regime', or 'trend_regime'
        output_storage: DataStorage instance where flow regimes parquet files are stored

    Returns:
        Flowregime data as polars dataframe

    Raises:
        FileNotFoundError: If no parquet files are found for the specified metric and regime.
    """

    file_list = output_storage.ls(recursive=True)

    file_list.sort()

    if not file_list:
        raise FileNotFoundError(f"No parquet files found for '{metric=}', '{regime=}' in file_list")

    dfs = []
    for file in file_list:
        with output_storage.get(file) as f:
            dfs.append(pl.read_parquet(f))

    if not dfs:
        raise FileNotFoundError(f"No parquet files found for '{metric=}', '{regime=}' in file_list")
    return pl.concat(dfs, rechunk=True)
