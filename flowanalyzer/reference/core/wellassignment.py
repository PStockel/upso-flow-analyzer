"""Module for assigning wells to reference data based on well test information."""

import logging

import polars as pl

from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.reference.core.schema import (
    SEPARATOR_NAME_COLUMN,
    UNIX_TIME_COLUMN,
    WELL_NAME_COLUMN,
    WELLTEST_UNIX_START_TIME_COLUMN,
    WELLTEST_UNIX_STOP_TIME_COLUMN,
)


def assign_wells_to_reference(  # noqa C901
    reference_data: dict[str, pl.DataFrame],
    field_mapping: FieldMapping,
    separator_name: str,
    welltest: pl.DataFrame,
    logger: logging.Logger | None = None,
) -> dict[str, pl.DataFrame]:
    """Assign wells to reference data based on well test information.

    Args:
        reference_data: Dictionary of reference data groups with separate columns for each phase.
        field_mapping: FieldMapping object mapping reference field names to column names in the
            reference_data DataFrames.
        welltest: DataFrame containing well test information with columns for well name and test
            times.
        separator_name: Name of the separator to filter well test data for.
        logger: Logger for logging information during the well assignment process.

    Returns:
        Dictionary mapping separator names to DataFrames with an additional column for
        assigned wells.
    """

    if welltest.is_empty():
        if logger:
            logger.warning("Well test data is empty. Skipping well assignment to reference data.")
        else:
            print("Warning: Well test data is empty. Skipping well assignment to reference data.")
        return {
            phase: ref.with_columns(pl.lit(None).alias(WELL_NAME_COLUMN))
            for phase, ref in reference_data.items()
        }

    if any([phase_data.is_empty() for phase_data in reference_data.values()]):
        if logger:
            logger.warning("One or more reference data phases are empty. Skipping well assignment.")
        else:
            print("Warning: One or more reference data phases are empty. Skipping well assignment.")
        return reference_data

    if WELL_NAME_COLUMN not in welltest.columns:
        if logger:
            logger.warning(
                f"Well test data does not contain required column '{WELL_NAME_COLUMN}'. "
                "Skipping well assignment to reference data."
            )
        return {
            phase: ref.with_columns(pl.lit(None).alias(WELL_NAME_COLUMN))
            for phase, ref in reference_data.items()
        }
    welltest_per_separator = welltest.filter(pl.col(SEPARATOR_NAME_COLUMN) == separator_name)
    well_names = welltest_per_separator[WELL_NAME_COLUMN].unique()
    interval_assignments: list[tuple[str, int, int]] = []

    for well_name in well_names:
        well_rows = welltest_per_separator.filter(pl.col(WELL_NAME_COLUMN) == well_name)
        interval_assignments.extend(
            well_rows.select(
                [
                    pl.col(WELL_NAME_COLUMN),
                    pl.col(WELLTEST_UNIX_START_TIME_COLUMN),
                    pl.col(WELLTEST_UNIX_STOP_TIME_COLUMN),
                ]
            ).iter_rows()
        )

    for phase, phase_data in reference_data.items():
        if WELL_NAME_COLUMN not in phase_data.columns:
            reference_data[phase] = phase_data.with_columns(
                pl.lit(None).cast(pl.Utf8).alias(WELL_NAME_COLUMN)
            )

        well_name_expression: pl.Expr = pl.col(WELL_NAME_COLUMN)
        for well_name, start_time, end_time in interval_assignments:
            well_name_expression = (
                pl.when(
                    (pl.col(UNIX_TIME_COLUMN) >= start_time)
                    & (pl.col(UNIX_TIME_COLUMN) <= end_time)
                )
                .then(pl.lit(well_name))
                .otherwise(well_name_expression)
            )

        reference_data[phase] = reference_data[phase].with_columns(
            well_name_expression.alias(WELL_NAME_COLUMN)
        )
    return reference_data
