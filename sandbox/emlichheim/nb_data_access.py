import marimo

__generated_with = "0.19.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import plotly.express as px
    from dotenv import load_dotenv
    import os
    from datetime import datetime
    import zoneinfo
    return datetime, load_dotenv, mo, os, pl, px, zoneinfo


@app.cell
def _(load_dotenv):
    _ = load_dotenv()
    return


@app.cell
def _(datetime, os, zoneinfo):
    STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT_NAME_OUT")

    START_DATE = datetime(2025, 9, 29, 0, tzinfo=zoneinfo.ZoneInfo("UTC"))
    END_DATE = datetime(2025, 9, 29, 23, tzinfo=zoneinfo.ZoneInfo("UTC"))
    SENSOR_ID = "rofm-n01-0012"
    EXPERIMENT_ID = "EM71_Doppler"
    JOB_NAME = "71_job_exp_emlichheim_inference"
    PARQUET_PATH = f"az://results/{SENSOR_ID}/{EXPERIMENT_ID}/{JOB_NAME}/flows/*.parquet"
    return (
        END_DATE,
        EXPERIMENT_ID,
        PARQUET_PATH,
        SENSOR_ID,
        START_DATE,
        STORAGE_ACCOUNT,
    )


@app.cell
def _(END_DATE, PARQUET_PATH, START_DATE, STORAGE_ACCOUNT, pl):
    df = pl.scan_parquet(
        PARQUET_PATH,
        storage_options={
            "account_name": STORAGE_ACCOUNT,
        },
    )

    df_plot = (
        df.select(
            "date",
            "timestamp",
            "sensor_id",
            "experiment_id",
            "dagster_run_id",
            "mlflow_model_run_id",
            "source_file",
            "flow_velocity",
        )
        .filter(
            pl.col("date").is_between(START_DATE.date(), END_DATE.date()),
            pl.col("timestamp").is_between(START_DATE, END_DATE),
        )
        .group_by(
            pl.col("timestamp").dt.truncate("5s"),
            "source_file",
        )
        .agg(pl.col("flow_velocity").mean().alias("avg_flow_velocity"))
        .sort("timestamp")
        .collect()
    )
    return df, df_plot


@app.cell
def _(df, pl):
    metadata = (
        df.select(
            "dagster_run_id",
            "mlflow_model_run_id",
            "sensor_id",
            "experiment_id",
            pl.col("timestamp").min().alias("start_time"),
            pl.col("timestamp").max().alias("end_time"),
            pl.len().alias("n_rows"),
        )
        .unique()
        .collect()
    )
    return (metadata,)


@app.cell
def _(metadata, mo):
    mo.md(f"""
    # Metadata

    - Dagster Run ID: { metadata['dagster_run_id'][0] }
    - MLflow Model Run ID: { metadata['mlflow_model_run_id'][0] }
    - Sensor ID: { metadata['sensor_id'][0] }
    - Experiment ID: { metadata['experiment_id'][0] }
    - Start Time: { metadata['start_time'][0] }
    - End Time: { metadata['end_time'][0] }
    - number of rows of raw data: { metadata['n_rows'][0] }
    """)
    return


@app.cell
def _(EXPERIMENT_ID, SENSOR_ID, df_plot, px):
    # add axis labels and title
    px.line(
        df_plot,
        x="timestamp",
        y="avg_flow_velocity",
        color="source_file",
        title=f"Flow Velocity over Time for Sensor {SENSOR_ID} - Experiment {EXPERIMENT_ID}",
        labels={
            "timestamp": "Timestamp",
            "avg_flow_velocity": "Average Flow Velocity (m/s)",
            "source_file": "Source File",
        },
    )
    return


@app.cell
def _(df, pl):
    df.group_by(pl.col("timestamp").dt.truncate("1h")).agg(pl.len()).collect()
    return


@app.cell
def _(END_DATE, START_DATE, STORAGE_ACCOUNT, pl):
    (
        pl.scan_delta(
            "az://deltalake/emlichheim/flow_velocities",
            storage_options={"account_name": STORAGE_ACCOUNT},
        )
        .select(
            "date",
            "timestamp",
            "sensor_id",
            "experiment_id",
            "dagster_run_id",
            "mlflow_model_run_id",
            "source_file",
            "flow_velocity",
        )
        .filter(
            pl.col("date").is_between(START_DATE.date(), END_DATE.date()),
            pl.col("timestamp").is_between(START_DATE, END_DATE),
        )
        .group_by(
            pl.col("timestamp").dt.truncate("5s"),
            "source_file",
        )
        .agg(pl.col("flow_velocity").mean().alias("avg_flow_velocity"))
        .sort("timestamp")
        .collect()
    )
    return


if __name__ == "__main__":
    app.run()
