"""Module for calculating well test information from time-aligned process data."""

import polars as pl

from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.schema import (
    AVERAGE_CASING_PRESS_COLUMNS,
    AVERAGE_TUBING_PRESS_COLUMNS,
    FIXED_SCHEDULE_COLUMN,
    PRODUCTION_COLUMNS,
    SEPARATOR_NAME_COLUMN,
    TIME_COLUMN,
    UNIX_TIME_COLUMN,
    WELL_NAME_COLUMN,
    WELLTEST_START_TIME_COLUMN,
    WELLTEST_STOP_TIME_COLUMN,
    WELLTEST_UNIX_START_TIME_COLUMN,
    WELLTEST_UNIX_STOP_TIME_COLUMN,
)


def calculate_welltest(
    dataframe: pl.DataFrame,
    field_mapping: FieldMapping,
    scheduling_type: str,
) -> pl.DataFrame:
    """Extract well scheduling information from time-aligned process data.

    This operation extracts well scheduling information such as well names, scheduled start and
    end times, and other relevant details from the provided time-aligned process data. It uses
    the specified field mapping to identify the relevant columns in the DataFrame and applies any
    necessary transformations based on the configuration.

    Args:
        context: Dagster execution context
        timealigned_dataframe: DataFrame containing time-aligned process data
        field_mapping: Mapping of field names to identify relevant columns in the DataFrame
        config: Configuration for extracting well scheduling information

       Returns:
           DataFrame containing extracted well scheduling information.
    """

    field_welltest_df = pl.DataFrame()
    for well_mapping in field_mapping.wells.values():
        # Extract relevant columns based on the well mapping configuration

        well_name = well_mapping.name

        for well_separator in well_mapping.separator_scheduling:
            scheduling_column = well_separator.get("scheduling_column")
            separator_name = well_separator.get("separator_name", None)

            if scheduling_type == "spidervalve":
                if not well_separator.get(FIXED_SCHEDULE_COLUMN, False):
                    welltest_df = _get_welltest_intervals_for_spidervalve(
                        dataframe=dataframe,
                        well_name=well_name,
                        separator_name=separator_name,
                        scheduling_column=scheduling_column,
                    )
                else:
                    welltest_df = _get_welltest_intervals_for_single_line(
                        dataframe=dataframe,
                        separator_name=separator_name,
                        well_name=well_name,
                    )

            if not welltest_df.is_empty():
                field_welltest_df = pl.concat([field_welltest_df, welltest_df], how="diagonal")

    field_welltest_df = _get_welltest_production_for_intervals(
        well_test_dataframe=field_welltest_df,
        process_dataframe=dataframe,
        field_mapping=field_mapping,
    )

    field_welltest_df = _get_welltest_als_for_intervals(
        well_test_dataframe=field_welltest_df,
        process_dataframe=dataframe,
        field_mapping=field_mapping,
    )
    return field_welltest_df


def _get_welltest_production_for_intervals(
    well_test_dataframe: pl.DataFrame,
    process_dataframe: pl.DataFrame,
    field_mapping: FieldMapping,
) -> pl.DataFrame:
    """Calculate well production information for the given well test intervals.

    This function processes the specified time intervals in the well test DataFrame and extracts
    relevant production information from the process DataFrame based on the configuration defined
    in the separator mapping. It aggregates production data for each interval and formats it into
    a structured DataFrame.

    Args:
        well_test_dataframe: DataFrame containing start and stop times for well tests
        process_dataframe: DataFrame containing time-aligned process data
        time_column: Name of the column containing timestamps in the process DataFrame
        field_mapping: Configuration mapping for the field related to production data

    Returns:
        DataFrame containing aggregated production information for each well test interval.
    """

    # Initialize lists to store aggregated production for each interval
    oil_production = []
    water_production = []
    gas_production = []
    separator_names = []

    # Convert to dict for iteration
    well_test_rows = well_test_dataframe.to_dicts()

    # Process each well test interval
    for row in well_test_rows:
        start_time = row[WELLTEST_START_TIME_COLUMN]
        stop_time = row[WELLTEST_STOP_TIME_COLUMN]

        separator_name = row[SEPARATOR_NAME_COLUMN]
        separator_mapping = field_mapping.separators[separator_name]

        # Skip intervals with missing stop times
        if stop_time is None:
            oil_production.append(None)
            water_production.append(None)
            gas_production.append(None)
            separator_names.append(separator_mapping.name)
            continue

        # Filter process data for this time interval
        interval_data = process_dataframe.filter(
            (pl.col(TIME_COLUMN) >= start_time) & (pl.col(TIME_COLUMN) <= stop_time)
        )

        # Aggregate production data - get first and last values
        def get_production_change(df: pl.DataFrame, column: str) -> float | None:
            if column not in df.columns:
                return None
            series = df[column].drop_nulls()
            if len(series) > 1:
                return float(series[-1] - series[0])
            return None

        oil_prod = get_production_change(interval_data, separator_mapping.production_columns["oil"])
        water_prod = get_production_change(
            interval_data, separator_mapping.production_columns["water"]
        )
        gas_prod = get_production_change(interval_data, separator_mapping.production_columns["gas"])

        separator_names.append(separator_mapping.name)
        oil_production.append(oil_prod)
        water_production.append(water_prod)
        gas_production.append(gas_prod)

    # Add production columns to well test dataframe
    result_df = well_test_dataframe.with_columns(
        [
            pl.Series(
                f"{PRODUCTION_COLUMNS['oil']}_{separator_mapping.units['oil_unit']}", oil_production
            ),
            pl.Series(
                f"{PRODUCTION_COLUMNS['water']}_{separator_mapping.units['water_unit']}",
                water_production,
            ),
            pl.Series(
                f"{PRODUCTION_COLUMNS['gas']}_{separator_mapping.units['gas_unit']}", gas_production
            ),
        ]
    )

    return result_df


def _get_welltest_als_for_intervals(
    well_test_dataframe: pl.DataFrame,
    process_dataframe: pl.DataFrame,
    field_mapping: FieldMapping,
) -> pl.DataFrame:
    """Calculate well ALS (Artificial Lift System) information for the given well test intervals.

    This function processes the specified time intervals in the well test DataFrame and extracts
    relevant ALS information from the process DataFrame based on the configuration defined
    in the field mapping.

    Args:
        well_test_dataframe: DataFrame containing start and stop times for well tests
        process_dataframe: DataFrame containing time-aligned process data
        field_mapping: Configuration mapping for the field related to ALS data

    Returns:
        DataFrame containing aggregated ALS information for each well test interval.
    """

    # Convert to dict for iteration
    well_test_rows = well_test_dataframe.to_dicts()

    casing_pressures = []
    tubing_pressures = []

    # Process each well test interval
    for row in well_test_rows:
        start_time = row[WELLTEST_START_TIME_COLUMN]
        stop_time = row[WELLTEST_STOP_TIME_COLUMN]

        well_name = row[WELL_NAME_COLUMN]

        well_mapping = field_mapping.wells[well_name]

        casing_press_column = well_mapping.pressure_columns.get("casing_press_column", None)
        tubing_press_column = well_mapping.pressure_columns.get("tubing_press_column", None)

        tubing_press_unit = well_mapping.pressure_units.get("tubing_press_unit", "")
        casing_press_unit = well_mapping.pressure_units.get("casing_press_unit", "")

        # Skip intervals with missing stop times
        if stop_time is None:
            casing_pressures.append(None)
            tubing_pressures.append(None)
            continue

        # Filter process data for this time interval
        interval_data = process_dataframe.filter(
            (pl.col(TIME_COLUMN) >= start_time) & (pl.col(TIME_COLUMN) <= stop_time)
        )

        if casing_press_column:
            casing_press = (
                interval_data[casing_press_column].mean()
                if casing_press_column in interval_data.columns
                else None
            )
            casing_pressures.append(casing_press)
        else:
            casing_pressures.append(None)
        if tubing_press_column:
            tubing_press = (
                interval_data[tubing_press_column].mean()
                if tubing_press_column in interval_data.columns
                else None
            )
            tubing_pressures.append(tubing_press)
        else:
            tubing_pressures.append(None)

    # Add ALS columns to well test dataframe
    result_df = well_test_dataframe.with_columns(
        [
            pl.Series(f"{AVERAGE_CASING_PRESS_COLUMNS}_{casing_press_unit}", casing_pressures),
            pl.Series(f"{AVERAGE_TUBING_PRESS_COLUMNS}_{tubing_press_unit}", tubing_pressures),
        ]
    )

    return result_df


def _get_welltest_intervals_for_spidervalve(
    dataframe: pl.DataFrame,
    well_name: str,
    separator_name: str,
    scheduling_column: str,
) -> pl.DataFrame:
    """Calculate well scheduling information for spidervalve scheduling type.

    This function processes the specified scheduling column in the DataFrame according to the
    configuration defined in the separator mapping for spidervalve scheduling. It extracts relevant
    scheduling information and formats it into a structured DataFrame.

    Args:
        dataframe: DataFrame containing time-aligned process data
        well_name: Name of the well for which to extract scheduling information
        scheduling_column: Name of the column containing spidervalve scheduling information
        separator_name: Name of the separator for which to extract scheduling information

    Returns:
        DataFrame containing extracted well scheduling information for spidervalve scheduling type.
    """

    if scheduling_column not in dataframe.columns:
        return pl.DataFrame()  # Return empty DataFrame if scheduling column is missing

    time_column = TIME_COLUMN
    unix_time_column = UNIX_TIME_COLUMN

    # Include both time columns in the scheduling dataframe
    columns_to_select = [time_column, scheduling_column]
    if unix_time_column in dataframe.columns:
        columns_to_select.append(unix_time_column)

    scheduling_df = dataframe.select(columns_to_select).clone()
    scheduling_df = scheduling_df.drop_nulls(subset=[scheduling_column])

    # Detect transitions by comparing current value with previous value
    scheduling_df = scheduling_df.with_columns(
        pl.col(scheduling_column).shift(1).alias("prev_value")
    )

    # 0 to 1 transition: start timestamps
    start_mask = (pl.col("prev_value") == 0) & (pl.col(scheduling_column) == 1)
    start_times = scheduling_df.filter(start_mask)[time_column].to_list()

    # 1 to 0 transition: stop timestamps
    stop_mask = (pl.col("prev_value") == 1) & (pl.col(scheduling_column) == 0)
    stop_times = scheduling_df.filter(stop_mask)[time_column].to_list()

    # Extract unix timestamps if available
    start_unix_times = []
    stop_unix_times = []
    if unix_time_column in dataframe.columns:
        start_unix_times = scheduling_df.filter(start_mask)[unix_time_column].to_list()
        stop_unix_times = scheduling_df.filter(stop_mask)[unix_time_column].to_list()

    if len(stop_times) < len(start_times):
        # Assume last timestamp as stop if missing
        stop_times = [*stop_times, scheduling_df[time_column][-1]]
        if unix_time_column in dataframe.columns:
            stop_unix_times = [*stop_unix_times, scheduling_df[unix_time_column][-1]]
    elif len(stop_times) > len(start_times):
        # Assume first timestamp as start if missing
        start_times = [scheduling_df[time_column][0], *start_times]
        if unix_time_column in dataframe.columns:
            start_unix_times = [scheduling_df[unix_time_column][0], *start_unix_times]

    # Create result DataFrame with start and stop times
    result_dict = {
        WELLTEST_START_TIME_COLUMN: start_times,
        WELLTEST_STOP_TIME_COLUMN: stop_times,
        WELL_NAME_COLUMN: well_name,
        SEPARATOR_NAME_COLUMN: separator_name,
    }

    if unix_time_column in dataframe.columns:
        result_dict[WELLTEST_UNIX_START_TIME_COLUMN] = start_unix_times
        result_dict[WELLTEST_UNIX_STOP_TIME_COLUMN] = stop_unix_times

    result_df = pl.DataFrame(result_dict)

    return result_df


def _get_welltest_intervals_for_single_line(
    dataframe: pl.DataFrame,
    well_name: str,
    separator_name: str,
) -> pl.DataFrame:
    """Calculate well scheduling information for single line scheduling type.

    Args:
        dataframe: DataFrame containing time-aligned process data
        well_name: Name of the well for which to extract scheduling information
        separator_name: Name of the separator for which to extract scheduling information
        time_column: Name of the column containing time information

    Returns:
        DataFrame containing extracted well scheduling information for single line scheduling type.
    """
    dataframe = dataframe.drop_nulls(subset=[TIME_COLUMN])
    start_time = [dataframe[TIME_COLUMN][0]]
    stop_time = [dataframe[TIME_COLUMN][-1]]

    # Create result DataFrame with start and stop times
    result_dict = {
        WELLTEST_START_TIME_COLUMN: start_time,
        WELLTEST_STOP_TIME_COLUMN: stop_time,
        WELL_NAME_COLUMN: well_name,
        SEPARATOR_NAME_COLUMN: separator_name,
    }

    # Add unix timestamps if available
    if UNIX_TIME_COLUMN in dataframe.columns:
        start_unix_time = [dataframe[UNIX_TIME_COLUMN][0]]
        stop_unix_time = [dataframe[UNIX_TIME_COLUMN][-1]]
        result_dict[WELLTEST_UNIX_START_TIME_COLUMN] = start_unix_time
        result_dict[WELLTEST_UNIX_STOP_TIME_COLUMN] = stop_unix_time

    result_df = pl.DataFrame(result_dict)

    return result_df
