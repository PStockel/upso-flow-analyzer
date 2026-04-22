import marimo

__generated_with = "0.19.6"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import polars as pl
    import plotly.express as px
    from dotenv import load_dotenv
    import os
    from datetime import datetime
    import zoneinfo
    import yaml
    from pathlib import Path
    return Path, datetime, load_dotenv, mo, os, pl, px, yaml, zoneinfo


@app.cell(hide_code=True)
def _(load_dotenv):
    _ = load_dotenv()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Input Data
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Manually exported Field Process Data
    """)
    return


@app.cell
def _(pl):
    pl.read_csv(f"./data/reference/LCU_FOSTER/manual_export/FosterCTB_2026-04-06T0000.csv")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Manually Exported Well Test Data
    """)
    return


@app.cell
def _(pl):

    pl.read_excel(f"./data/reference/LCU_FOSTER/well_test_report/WellTestReport_Forster_20250302.xlsx")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Automatically Uploaded Field Process Data (DA70)
    """)
    return


@app.cell
def _(pl):
    pl.read_parquet(f"./data/reference/XTO_Muller/da70/decoded_2026_03_10_00_02_03.parquet")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Desired Outputs

    ## Formatted Well Test Report
    - Start and stop time per well test
    - Used Separator
    - Production rates per day (and cummulative volume)
    - ALS data

    ## Separator Reference Data with Well Assignments
    - flowrates and volume
    - one folder per separator
    - well assignment in one column

    ## Artificial lift information per well
    - Casing pressure
    - Tubing pressure
    - gas injection
    - ...


    ## Key Problem:
    ### Assigmnent of input fields to desired information
    ### --> Mapping file per field
    Contained Information
    - separator names with production columns
    - columns defining well scheduling (spider valve)
    - well names with ALS columns
    - uuids for tenant, field and wells from field management

    Mapping Generation
    - Skript to init mapping
    - Manual adaption to input data
    - Planned: Skript to get field automatically from input files (pattern matching)
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Mapping File
    """)
    return


@app.cell(hide_code=True)
def _(Path, mo, yaml):
    yaml_path = Path(f"./data/results/XTO_Muller/mapping.yaml")
    mapping_config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    pretty_yaml = yaml.dump(
        mapping_config,
        sort_keys=False,    # keep key order
        default_flow_style=False,  # block style
        indent=2,
    )
    mo.md(f"```yaml\n{pretty_yaml}\n```")
    return (mapping_config,)


@app.cell(hide_code=True)
def _(mapping_config):
    from flowanalyzer.reference.core.field import FieldMapping, create_visualization
    field_mapping = FieldMapping(mapping_config)
    print(create_visualization(field_mapping=field_mapping, width=200))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Pipelines

    ### - Two pipelines to process a broad variaty of customer input files with different file type and different formats
    ### - The pipelines can be started manually or triggered automatically with fixed period of when a new file arrives.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    preprocess_welltest_img = mo.image("sandbox/reviews/sprint0326/preprocess_welltest.png", width=300)  # or any size you like
    generate_welltest_img = mo.image("sandbox/reviews/sprint0326/generate_welltest.png", width=300) 
    preprocess_process_img = mo.image("sandbox/reviews/sprint0326/preprocess_process.png", width=500) 


    card1 = mo.vstack([
        mo.md("### Preprocess Welltest Report"),
        preprocess_welltest_img
    ], align="center")

    card2 = mo.vstack([
        mo.md("### Preprocess Field Process Data"),
        preprocess_process_img
    ], align="center")
    mo.hstack(
        [card1, card2],
        justify="start",
        align="start",
        gap=1.0
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Output Data
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cleaned Well test Reports
    """)
    return


@app.cell
def _(pl):
    pl.read_parquet(f"./data/results/LCU_Foster/cleaned_welltest/welltest_Foster.parquet")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cleaned Separator Reference Data
    """)
    return


@app.cell(hide_code=True)
def _(datetime, os, pl, zoneinfo):
    STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT_NAME_OUT")

    START_DATE = datetime(2025, 11, 1, 0, tzinfo=zoneinfo.ZoneInfo("UTC"))
    END_DATE = datetime(2026, 5, 6, 23, tzinfo=zoneinfo.ZoneInfo("UTC"))

    Phase = "oil"

    PARQUET_PATH = f"./data/results/XTO_Muller/separators/Test_Separator_2/cleaned_reference/{Phase}*.parquet"

    df_ref = pl.scan_parquet(
        PARQUET_PATH,
        storage_options={
            "account_name": STORAGE_ACCOUNT,
        },missing_columns="insert"
    )


    df_plot = (
        df_ref.select(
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

    df_ref[::100]
    return END_DATE, Phase, START_DATE, STORAGE_ACCOUNT, df_plot


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Cleaned Artifical Lift Data
    """)
    return


@app.cell(hide_code=True)
def _(END_DATE, START_DATE, STORAGE_ACCOUNT, pl):


    df_gaslift = pl.scan_parquet(
        f"./data/results/XTO_Muller/wells/Muller 31x-12C/cleaned_gaslift/*.parquet",
        storage_options={
            "account_name": STORAGE_ACCOUNT,
        },missing_columns="insert"
    )

    df_gaslift_plot = (
        df_gaslift.select(
            "time",
            "unix_timestamp",
            "casing_pressure_psia",
            "tubing_pressure_psia"
        )
        .filter(
            pl.col("time").is_between(START_DATE.date(), END_DATE.date()),
        )
        .collect()
    )

    df_gaslift[:10]
    return (df_gaslift_plot,)


@app.cell(hide_code=True)
def _(df_gaslift_plot, px):
    px.scatter(
        df_gaslift_plot,
        x="time",
        y="tubing_pressure_psia",
        title=f"Well Head Pressure over Time ",
        labels={
            "time": "Timestamp",
            "tubing_pressure_psia": "Well head Pressure [psig] ",
        },
    )
    return


if __name__ == "__main__":
    app.run()
