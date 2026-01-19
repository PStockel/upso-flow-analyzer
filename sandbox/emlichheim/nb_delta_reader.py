import marimo

__generated_with = "0.19.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return


@app.cell
def _():
    import polars as pl
    from dotenv import load_dotenv
    from flowanalyzer.datastorage.datastoragefactory import create_data_storage
    import plotly.express as px
    import os
    import pickle
    import numpy as np

    load_dotenv()
    return create_data_storage, os, pl, px


@app.cell
def _(create_data_storage, os):
    storage = create_data_storage(path=os.getenv("OUTPUT_DELTA_LAKE_LOCATION"))
    type(storage)

    storage.ls(recursive=True)[:10]
    return (storage,)


@app.cell
def _(storage):
    df_dagster = storage.read_delta("71_job_exp_emlichheim_inference/doppler_velocities.delta").sort("timestamp", "source_file")
    df_dagster.head()
    return (df_dagster,)


@app.cell
def _(df_dagster):
    df_dagster.columns
    return


@app.cell
def _(df_dagster):
    df_dagster.shape
    return


@app.cell
def _(df_dagster, pl, px):
    px.line(
        df_dagster
        .group_by(
            "source_file",
            pl.col("timestamp").dt.truncate("5s")
        )
        .agg(flow_velocity = pl.col("flow_velocity").mean())
        .sort("timestamp"),
        x="timestamp",
        y="flow_velocity",
        color="source_file",
    )
    return


if __name__ == "__main__":
    app.run()
