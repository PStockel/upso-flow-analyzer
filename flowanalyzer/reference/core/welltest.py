"""Module for calculating well test information from time-aligned process data."""

import pandas as pd

from flowanalyzer.reference.core.field import FieldMapping, SeparatorMapping
from flowanalyzer.reference.core.schema import (
    PRODUCTION_COLUMNS,
    SEPARATOR_NAME_COLUMN,
    WELL_NAME_COLUMN,
    WELLTEST_START_TIME_COLUMN,
    WELLTEST_STOP_TIME_COLUMN,
    WELLTEST_UNIX_START_TIME_COLUMN,
    WELLTEST_UNIX_STOP_TIME_COLUMN,
)


def calculate_welltest(
    dataframe: pd.DataFrame,
    field_mapping: FieldMapping,
    scheduling_type: str,
) -> pd.DataFrame:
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

    field_welltest_df = pd.DataFrame()
    for well_mapping in field_mapping.wells.values():
        # Extract relevant columns based on the well mapping configuration

        well_name = well_mapping.name

        for well_separator in well_mapping.separator_scheduling:
            separator_name = well_separator.get(SEPARATOR_NAME_COLUMN)
            scheduling_column = well_separator.get("scheduling_column")

            separator_mapping = field_mapping.separators[separator_name]

            if scheduling_type == "spidervalve":
                if not well_separator.get("single_line", False):
                    welltest_df = _get_welltest_intervals_for_spidervalve(
                        dataframe=dataframe,
                        well_name=well_name,
                        time_column=field_mapping.timestamps_column,
                        scheduling_column=scheduling_column,
                    )
                else:
                    welltest_df = _get_welltest_intervals_for_single_line(
                        dataframe=dataframe,
                        well_name=well_name,
                        time_column=field_mapping.timestamps_column,
                    )

            welltest_df = _get_welltest_production_for_intervals(
                well_test_dataframe=welltest_df,
                process_dataframe=dataframe,
                time_column=field_mapping.timestamps_column,
                separator_mapping=separator_mapping,
            )
            field_welltest_df = pd.concat([field_welltest_df, welltest_df], ignore_index=True)

    return field_welltest_df


def _get_welltest_production_for_intervals(
    well_test_dataframe: pd.DataFrame,
    process_dataframe: pd.DataFrame,
    time_column: str,
    separator_mapping: SeparatorMapping,
) -> pd.DataFrame:
    """Calculate well production information for the given well test intervals.

    This function processes the specified time intervals in the well test DataFrame and extracts
    relevant production information from the process DataFrame based on the configuration defined
    in the separator mapping. It aggregates production data for each interval and formats it into
    a structured DataFrame.

    Args:
        well_test_dataframe: DataFrame containing start and stop times for well tests
        process_dataframe: DataFrame containing time-aligned process data
        time_column: Name of the column containing timestamps in the process DataFrame
        separator_mapping: Configuration mapping for the separator related to production data

    Returns:
        DataFrame containing aggregated production information for each well test interval.
    """

    production_columns = {}
    for col_name in separator_mapping.columns:
        # Identify which columns are oil, water, or gas based on naming or mapping attributes
        # This assumes the mapping dict has keys like "oil_production_column", etc.
        if "oil" in col_name.lower():
            production_columns["oil"] = col_name
        elif "water" in col_name.lower():
            production_columns["water"] = col_name
        elif "gas" in col_name.lower():
            production_columns["gas"] = col_name

    # Initialize lists to store aggregated production for each interval
    oil_production = []
    water_production = []
    gas_production = []
    separator_names = []
    # Process each well test interval
    for _, row in well_test_dataframe.iterrows():
        start_time = row[WELLTEST_START_TIME_COLUMN]
        stop_time = row[WELLTEST_STOP_TIME_COLUMN]

        # Skip intervals with missing stop times
        if pd.isna(stop_time):
            oil_production.append(None)
            water_production.append(None)
            gas_production.append(None)
            continue

        # Filter process data for this time interval
        interval_mask = (process_dataframe[time_column] >= start_time) & (
            process_dataframe[time_column] <= stop_time
        )
        interval_data = process_dataframe.loc[interval_mask]

        # Aggregate production data (sum or mean depending on your needs)
        # Using sum here as typical for production volumes
        oil_interval_data = (
            interval_data[separator_mapping.oil_column].dropna()
            if separator_mapping.oil_column in interval_data.columns
            else pd.Series(dtype=float)
        )
        water_interval_data = (
            interval_data[separator_mapping.water_column].dropna()
            if separator_mapping.water_column in interval_data.columns
            else pd.Series(dtype=float)
        )
        gas_interval_data = (
            interval_data[separator_mapping.gas_column].dropna()
            if separator_mapping.gas_column in interval_data.columns
            else pd.Series(dtype=float)
        )
        oil_prod = (
            (oil_interval_data.iloc[-1] - oil_interval_data.iloc[0])
            if len(oil_interval_data) > 1
            else None
        )
        water_prod = (
            (water_interval_data.iloc[-1] - water_interval_data.iloc[0])
            if len(water_interval_data) > 1
            else None
        )
        gas_prod = (
            (gas_interval_data.iloc[-1] - gas_interval_data.iloc[0])
            if len(gas_interval_data) > 1
            else None
        )

        separator_names.append(separator_mapping.name)
        oil_production.append(oil_prod)
        water_production.append(water_prod)
        gas_production.append(gas_prod)

    # Add production columns to well test dataframe
    result_df = well_test_dataframe.copy()
    result_df[SEPARATOR_NAME_COLUMN] = separator_names
    result_df[PRODUCTION_COLUMNS["oil"]] = oil_production
    result_df[PRODUCTION_COLUMNS["water"]] = water_production
    result_df[PRODUCTION_COLUMNS["gas"]] = gas_production

    return result_df


def _get_welltest_intervals_for_spidervalve(
    dataframe: pd.DataFrame,
    well_name: str,
    time_column: str,
    scheduling_column: str,
) -> pd.DataFrame:
    """Calculate well scheduling information for spidervalve scheduling type.

    This function processes the specified scheduling column in the DataFrame according to the
    configuration defined in the separator mapping for spidervalve scheduling. It extracts relevant
    scheduling information and formats it into a structured DataFrame.

    Args:
        dataframe: DataFrame containing time-aligned process data
        scheduling_column: Name of the column containing spidervalve scheduling information
        separator_mapping: Configuration mapping for the separator related to spidervalve scheduling

    Returns:
        DataFrame containing extracted well scheduling information for spidervalve scheduling type.
    """

    if scheduling_column not in dataframe.columns:
        return pd.DataFrame()  # Return empty DataFrame if scheduling column is missing

    unix_time_column = f"unix_{time_column}"

    # Include both time columns in the scheduling dataframe
    columns_to_select = [time_column, scheduling_column]
    if unix_time_column in dataframe.columns:
        columns_to_select.append(unix_time_column)

    scheduling_df = dataframe[columns_to_select].copy()
    scheduling_df.dropna(subset=[scheduling_column], inplace=True)

    # Detect transitions by comparing current value with previous value
    scheduling_df["prev_value"] = scheduling_df[scheduling_column].shift(1)

    # 0 to 1 transition: start timestamps
    start_mask = (scheduling_df["prev_value"] == 0) & (scheduling_df[scheduling_column] == 1)
    start_times = scheduling_df.loc[start_mask, time_column].tolist()

    # 1 to 0 transition: stop timestamps
    stop_mask = (scheduling_df["prev_value"] == 1) & (scheduling_df[scheduling_column] == 0)
    stop_times = scheduling_df.loc[stop_mask, time_column].tolist()

    # Extract unix timestamps if available
    start_unix_times = []
    stop_unix_times = []
    if unix_time_column in dataframe.columns:
        start_unix_times = scheduling_df.loc[start_mask, unix_time_column].tolist()
        stop_unix_times = scheduling_df.loc[stop_mask, unix_time_column].tolist()

    if len(stop_times) < len(start_times):
        # Assume last timestamp as stop if missing
        stop_times = [*stop_times, scheduling_df[time_column].iloc[-1]]
        if unix_time_column in dataframe.columns:
            stop_unix_times = [*stop_unix_times, scheduling_df[unix_time_column].iloc[-1]]
    elif len(stop_times) > len(start_times):
        # Assume first timestamp as start if missing
        start_times = [scheduling_df[time_column].iloc[0], *start_times]
        if unix_time_column in dataframe.columns:
            start_unix_times = [scheduling_df[unix_time_column].iloc[0], *start_unix_times]

    # Create result DataFrame with start and stop times
    result_dict = {
        WELLTEST_START_TIME_COLUMN: start_times,
        WELLTEST_STOP_TIME_COLUMN: stop_times,
        WELL_NAME_COLUMN: well_name,
    }

    if unix_time_column in dataframe.columns:
        result_dict[WELLTEST_UNIX_START_TIME_COLUMN] = start_unix_times
        result_dict[WELLTEST_UNIX_STOP_TIME_COLUMN] = stop_unix_times

    result_df = pd.DataFrame(result_dict)

    return result_df


def _get_welltest_intervals_for_single_line(
    dataframe: pd.DataFrame,
    well_name: str,
    time_column: str,
) -> pd.DataFrame:
    """Calculate well scheduling information for single line scheduling type.

    Args:
        dataframe: DataFrame containing time-aligned process data
        well_name: Name of the well for which to extract scheduling information
        time_column: Name of the column containing time information

    Returns:
        DataFrame containing extracted well scheduling information for single line scheduling type.
    """
    dataframe.dropna(subset=[time_column], inplace=True)
    start_time = [dataframe[time_column].iloc[0]]
    stop_time = [dataframe[time_column].iloc[-1]]

    unix_time_column = f"unix_{time_column}"

    # Create result DataFrame with start and stop times
    result_dict = {
        WELLTEST_START_TIME_COLUMN: start_time,
        WELLTEST_STOP_TIME_COLUMN: stop_time,
        WELL_NAME_COLUMN: well_name,
    }

    # Add unix timestamps if available
    if unix_time_column in dataframe.columns:
        start_unix_time = [dataframe[unix_time_column].iloc[0]]
        stop_unix_time = [dataframe[unix_time_column].iloc[-1]]
        result_dict[WELLTEST_UNIX_START_TIME_COLUMN] = start_unix_time
        result_dict[WELLTEST_UNIX_STOP_TIME_COLUMN] = stop_unix_time

    result_df = pd.DataFrame(result_dict)

    return result_df
