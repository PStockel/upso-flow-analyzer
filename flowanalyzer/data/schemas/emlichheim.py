"""Schema for Emlichheim flow data."""

from typing import Annotated

import pandera.polars as pa
import polars as pl
from pandera.engines.polars_engine import DateTime

from flowanalyzer.data.schemas.base_schema import BaseSchema


class EmlichheimFlowDataSchema(BaseSchema):
    """Schema for Emlichheim flow data."""

    date: pl.Date
    created_at: Annotated[DateTime, True, "UTC", "us"]
    experiment_id: pl.Utf8
    sensor_id: pl.Utf8
    dagster_run_id: pl.Utf8
    mlflow_model_run_id: pl.Utf8
    source_file: pl.Utf8 = pa.Field(str_matches=r".*\.hdf5$|.*\.h5$")
    timestamp: Annotated[DateTime, True, "UTC", "us"]
    flow_velocity: pl.Float32
    liquid_flowrate: pl.Float32 = pa.Field(nullable=True)
