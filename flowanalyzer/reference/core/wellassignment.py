"""Module for assigning wells to reference data based on well test information."""

import logging

import pandas as pd

from flowanalyzer.reference.core.schema import (
    SEPARATOR_NAME_COLUMN,
    UNIX_TIME_COLUMN,
    WELL_NAME_COLUMN,
    WELLTEST_UNIX_START_TIME_COLUMN,
    WELLTEST_UNIX_STOP_TIME_COLUMN,
)


def assign_wells_to_reference(
    reference_data: dict[str, pd.DataFrame],
    field_mapping: dict[str, str],
    separator_name: str,
    welltest: pd.DataFrame,
    logger: logging.Logger | None = None,
) -> dict[str, pd.DataFrame]:
    """Assign wells to reference data based on well test information.

    Args:
        reference_data: Dictionary of reference data groups with separate columns for each phase.
        field_mapping: Dictionary mapping reference field names to column names in the
            reference_data DataFrames.
        welltest: DataFrame containing well test information with columns for well name and test
            times.

    Returns:
        Dictionary mapping separator names to DataFrames with an additional column for
        assigned wells.
    """

    welltest_per_separator = welltest[welltest[SEPARATOR_NAME_COLUMN] == separator_name]
    well_names = welltest_per_separator[WELL_NAME_COLUMN].unique()

    for well_name in well_names:
        well_rows = welltest_per_separator[welltest_per_separator[WELL_NAME_COLUMN] == well_name]
        start_times = well_rows[WELLTEST_UNIX_START_TIME_COLUMN]
        end_times = well_rows[WELLTEST_UNIX_STOP_TIME_COLUMN]
        for start_time, end_time in zip(start_times, end_times):
            for phase, phase_data in reference_data.items():
                reference_data[phase][WELL_NAME_COLUMN] = (
                    None  # Initialize well_name column with None or NaN
                )
                reference_data[phase].loc[
                    (reference_data[phase][UNIX_TIME_COLUMN] >= start_time)
                    & (reference_data[phase][UNIX_TIME_COLUMN] <= end_time),
                    WELL_NAME_COLUMN,
                ] = well_name

    return reference_data
