import marimo

__generated_with = "0.19.6"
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
    return datetime, load_dotenv, os, pl, px, zoneinfo


@app.cell
def _(load_dotenv):
    _ = load_dotenv()
    return


@app.cell
def _(datetime, os, zoneinfo):
    STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT_NAME_OUT")

    START_DATE = datetime(2025, 11, 1, 0, tzinfo=zoneinfo.ZoneInfo("UTC"))
    END_DATE = datetime(2026, 4, 6, 23, tzinfo=zoneinfo.ZoneInfo("UTC"))

    Phase = "water"

    PARQUET_PATH = f"./data/results/LCU_FOSTER/separators/LCU_Foster_Separator_801/cleaned_reference/{Phase}*.parquet"
    return END_DATE, PARQUET_PATH, Phase, START_DATE, STORAGE_ACCOUNT


@app.cell
def _(PARQUET_PATH, STORAGE_ACCOUNT, pl):
    df = pl.scan_parquet(
        PARQUET_PATH,
        storage_options={
            "account_name": STORAGE_ACCOUNT,
        },extra_columns="ignore"
    )

    print(df.columns)
    return (df,)


@app.cell
def _(END_DATE, START_DATE, df, pl):

    df_plot = (
        df.select(
            "time",
            "unix_timestamp",
            "flowrate_m3/h",
            "well_name"
        )
        .filter(
            pl.col("time").is_between(START_DATE.date(), END_DATE.date()),
        )
        .collect()
    )



    return (df_plot,)


@app.cell
def _(Phase, df_plot, px):

    px.scatter(
        df_plot,
        x="time",
        y="flowrate_m3/h",
        title=f"{Phase} Flowrate over Time ",
        labels={
            "time": "Timestamp",
            "flowrate_m3/h": "Flowrate (m3/s)",
        },
    )
    return


@app.cell
def _(df_plot, px):



    px.scatter(
        df_plot,
        x="time",
        y="flowrate_m3/h",
        color="well_name",
        title=f"Flowrate over Time ",
        labels={
            "time": "Timestamp",
            "flowrate_m3/h": "Flowrate (m3/s)",
        },
    )
    return


if __name__ == "__main__":
    app.run()
