"""Data processing functions for Emlichheim doppler velocity data."""

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandera as pa
import polars as pl

from dagster import OpExecutionContext
from flowanalyzer.data.schemas.emlichheim import EmlichheimFlowDataSchema
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel


@pa.check_output(EmlichheimFlowDataSchema)
def create_doppler_velocity_dataframe(
    timestamps: list[float],
    velocities: list[float],
    liquid_flowrates: list[float | None],
    source_filename: str,
    context: OpExecutionContext,
    noise_cleaning_model: EmlichheimNoiseCleaningModel,
) -> pl.DataFrame:
    """Create a polars DataFrame with doppler velocity data and metadata.

    Args:
        timestamps: List of timestamps from doppler states.
        velocities: List of velocities computed from doppler signals.
        liquid_flowrates: List of liquid flowrates computed from velocities.
        source_filename: Name of the source HDF5 file.
        context: Dagster op execution context.
        noise_cleaning_model: Noise cleaning model with run_id.

    Returns:
        pl.DataFrame: DataFrame with doppler velocities and metadata.
    """
    # Extract metadata from context
    experiment_id = context.run_config["resources"]["emat_input_storage"]["config"]["experiment_id"]
    sensor_id = context.run_config["resources"]["emat_input_storage"]["config"]["sensor_id"]
    dagster_run_id = context.dagster_run.run_id
    mlflow_model_run_id = noise_cleaning_model.run_id

    now = datetime.now(tz=ZoneInfo("UTC"))

    # Build DataFrame data and schema based on whether liquid_flowrates is provided
    df_data = {
        "timestamp": (np.array(timestamps) * 1e6).astype(np.int64),
        "flow_velocity": np.array(velocities),
        "liquid_flowrate": liquid_flowrates,
        "source_file": source_filename,
        "dagster_run_id": dagster_run_id,
        "mlflow_model_run_id": mlflow_model_run_id,
    }

    df_schema = {
        "timestamp": pl.Int64,
        "flow_velocity": pl.Float32,
        "liquid_flowrate": pl.Float32,
        "source_file": pl.Utf8,
        "dagster_run_id": pl.Utf8,
        "mlflow_model_run_id": pl.Utf8,
    }

    # Build select columns list
    select_columns = [
        "date",
        "created_at",
        "experiment_id",
        "sensor_id",
        "dagster_run_id",
        "mlflow_model_run_id",
        "source_file",
        "timestamp",
        "flow_velocity",
        "liquid_flowrate",
    ]

    df = (
        pl.DataFrame(df_data, schema=df_schema)
        .with_columns(
            timestamp=pl.from_epoch("timestamp", time_unit="us"),
            created_at=pl.lit(now),
        )
        .with_columns(
            date=pl.col("timestamp").dt.date(),
            experiment_id=pl.lit(experiment_id),
            sensor_id=pl.lit(sensor_id),
        )
        .select(select_columns)
    )
    return df
