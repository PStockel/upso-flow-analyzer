"""Ops for well test report preprocessing pipeline.

This module contains thin wrapper ops around business logic functions for preprocessing
reference data. Each op corresponds to a step in the reference preprocessing pipeline:
loading, aligning time, standardizing, filtering, calculating flow, segmenting, and saving.

The ops are designed to be chained together in a Dagster job to create an end-to-end
preprocessing workflow.
"""

import polars as pl

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.data.flow.welltest import (
    load_raw_welltest_files,
    load_welltest_files,
    save_welltest_data,
)
from flowanalyzer.reference.configs import (
    AlignTimeConfig,
    CalculateWellTestConfig,
    CleanedReferenceOutputConfig,
    LoadRawWellTestConfig,
)
from flowanalyzer.reference.core.aligntime import align_time_dataframe
from flowanalyzer.reference.core.constants import STANDARD_VOLUME_UNITS
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.schema import WELLTEST_START_TIME_COLUMN, WELLTEST_STOP_TIME_COLUMN
from flowanalyzer.reference.core.standardize import (
    combine_meters_welltest_data,
    convert_welltest_data_units,
)
from flowanalyzer.reference.core.welltest import calculate_welltest
from flowanalyzer.utils.filenames import Dirnames


@op(
    required_resource_keys={"reference_storage"},
    out={
        "welltest": Out(),
        "welltest_units": Out(),
    },
)
def load_raw_welltest_op(
    context: OpExecutionContext,
    field_mapping: FieldMapping,
    config: LoadRawWellTestConfig,
) -> tuple[Output[pl.DataFrame], Output[dict[str, str]]]:
    """Load raw well test data from storage.

    Wraps the load_raw_welltest_files() function to load well test data from CSV,
    Excel, or other file formats into a pandas DataFrame.

    Args:
        context: Dagster op execution context providing resources and logging.
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame.
        config: Configuration for loading raw well test files (filter, columns, etc.).

    Returns:
        tuple containing:
            - pandas DataFrame with the raw well test data
            - dictionary with well test units for oil, water, and gas
    """
    welltest_data = load_raw_welltest_files(
        reference_storage=context.resources.reference_storage,
        field_mapping=field_mapping,
        config=config,
        logger=context.log,
    )

    context.log.info(
        f"Loaded {len(welltest_data)} well test data groups "
        f"with filter string '{config.filter_string}'"
    )

    welltest_units = {
        "oil": config.oil_unit,
        "water": config.water_unit,
        "gas": config.gas_unit,
    }
    return (Output(welltest_data, "welltest"), Output(welltest_units, "welltest_units"))


@op
def align_time_welltest_op(
    context: OpExecutionContext,
    welltest: pl.DataFrame,
    config: AlignTimeConfig,
) -> pl.DataFrame:
    """Align raw well test data by time windowing and unix timestamp calculation.

    Wraps the align_time_welltest_data() function to apply time windowing and
    compute Unix timestamps for each well test data group.

    Args:
        context: Dagster op execution context providing logging.
        welltest: Raw well test data as a pandas DataFrame.
        config: Configuration for time alignment (time window, timezone).

    Returns:
        DataFrame of time-aligned well test data with unix timestamps.
    """
    context.log.info(f"Aligning raw well test data with parameters: {config}")
    welltest_time_aligned = align_time_dataframe(
        dataframe=welltest,
        align_time_config=config,
        time_columns=[WELLTEST_START_TIME_COLUMN, WELLTEST_STOP_TIME_COLUMN],
        logger=context.log,
    )
    return welltest_time_aligned


@op(
    out={
        "welltest": Out(),
        "welltest_units": Out(),
    },
)
def calculate_welltest_op(
    context: OpExecutionContext,
    timealigned_process_data: pl.DataFrame,
    field_mapping: FieldMapping,
    config: CalculateWellTestConfig,
) -> tuple[Output[pl.DataFrame], Output[dict[str, str]]]:
    """Calculate well test information from time-aligned process data.

    Args:
        context: Dagster execution context
        timealigned_process_data: DataFrame containing time-aligned process data
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame
        config: Configuration for calculating well test data

    Returns:
        DataFrame containing time-aligned process data
    """

    welltest_df = calculate_welltest(
        dataframe=timealigned_process_data,
        field_mapping=field_mapping,
        scheduling_type=config.scheduling_type,
    )

    welltest_units = field_mapping.get_production_units(logger=context.log)

    return (Output(welltest_df, "welltest"), Output(welltest_units, "welltest_units"))


@op
def standardize_welltest_op(
    context: OpExecutionContext,
    welltest: pl.DataFrame,
    welltest_units: dict[str, str],
) -> pl.DataFrame:
    """Standardize reference data (column names, units, cleaning).

    Wraps the standardize_reference_data() function to standardize column names,
    convert units, and clean redundant data.

    Args:
        context: Dagster op execution context providing logging.
        reference_time_aligned: DataFrame of time-aligned well test data.
        welltest_units: Dictionary with well test units for oil, water, and gas.

    Returns:
        DataFrame of standardized well test data.
    """
    context.log.info(
        f"Convert volume units to standard units "
        f"(oil: {STANDARD_VOLUME_UNITS['oil']}, water: "
        f"{STANDARD_VOLUME_UNITS['water']}, gas: {STANDARD_VOLUME_UNITS['gas']})"
    )
    reference_standardized_data = convert_welltest_data_units(
        reference_data=welltest,
        welltest_units=welltest_units,
        logger=context.log,
    )

    reference_standardized_data = combine_meters_welltest_data(
        reference_data=reference_standardized_data, logger=context.log
    )

    return reference_standardized_data


@op(required_resource_keys={"reference_output_storage"})
def save_welltest_output_op(
    context: OpExecutionContext,
    welltest_standardized: pl.DataFrame,
    field_mapping: FieldMapping,
    config: CleanedReferenceOutputConfig,
) -> None:
    """Save processed welltest data to storage.

    Wraps the save_welltest_data() function to save the final processed
    welltest data to the configured output storage location.

    Args:
        context: Dagster op execution context providing resources and logging.
        welltest_standardized: DataFrame of standardized welltest data to save.
        config: Configuration for output format and storage.

    """
    context.log.info(f"Saving welltest data to storage with parameters: {config}")

    save_welltest_data(
        data_storage=context.resources.reference_output_storage,
        reference_data=welltest_standardized,
        field_mapping=field_mapping,
        file_extension=config.file_extension,
        logger=context.log,
        sub_directory=Dirnames.cleaned_welltest,
    )
    context.log.info("Reference data saved successfully.")


@op(
    required_resource_keys={"reference_output_storage"},
    out={
        "welltest": Out(),
        "welltest_units": Out(),
    },
)
def load_welltest_op(
    context: OpExecutionContext,
    field_mapping: FieldMapping,
) -> tuple[Output[pl.DataFrame], Output[dict]]:
    """Load raw well test data from storage.

    Wraps the load_welltest_files() function to load well test data from CSV,
    Excel, or other file formats into a pandas DataFrame.

    Args:
        context: Dagster op execution context providing resources and logging.
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame.

    Returns:
        tuple containing:
            - pandas DataFrame with the raw well test data
            - dictionary with well test units for oil, water, and gas
    """
    welltest_data, welltest_units = load_welltest_files(
        reference_storage=context.resources.reference_output_storage,
        field_mapping=field_mapping,
        logger=context.log,
    )

    return (Output(welltest_data, "welltest"), Output(welltest_units, "welltest_units"))
