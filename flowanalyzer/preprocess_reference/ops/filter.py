"""
This module provides functions to filter reference data based on various criteria.
It includes filtering by columns, time ranges, and attributes.
"""

import logging
from typing import Any

import pandas as pd

from flowanalyzer.preprocess_reference.configs import (
    FilterConfig,
)
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup


def filter_reference_data(
    reference_group: ReferenceDataGroup,
    filter_config: FilterConfig,
    logger: logging.Logger,
) -> ReferenceDataGroup:
    """
    Filters the reference DataFrame based on the provided parameters.

    Args:
        reference_group: The data group containing the DataFrame and its unit.
        filter_config: Configuration parameters for filtering operations.
            - filter_by_columns: Configuration for removing specified columns.
            - filter_by_time: Configuration for filtering by time range.
            - filter_by_attributes: Configuration for filtering by attributes.
        logger: Logger for logging information during the filtering process.
    """
    reference_data = reference_group.data.copy()

    if filter_config.filter_by_columns:
        logger.info("Applying filter_by_columns")
        reference_data = drop_specified_columns(
            reference_data=reference_data,
            columns_to_remove=filter_config.filter_by_columns.columns_to_remove,
        )
    # if filter_config.filter_by_time:
    #     logger.info("Applying filter_by_time")
    #     reference_data = filter_by_time_range(
    #         reference_data=reference_data,
    #         time_col=filter_config.filter_by_time.time_column,
    #         start_time=filter_config.filter_by_time.start_time,
    #         end_time=filter_config.filter_by_time.end_time,
    #     )
    if filter_config.filter_by_attributes:
        logger.info("Applying filter_by_attributes")
        reference_data = filter_by_attributes_rules(
            reference_data=reference_data,
            required_non_null=filter_config.filter_by_attributes.required_non_null,
            invalid_values_per_col=filter_config.filter_by_attributes.invalid_values_per_col,
        )
    if all(getattr(filter_config, field) is None for field in filter_config.__class__.model_fields):
        logger.info("All filter parameters are None, returning original DataFrame")

    return ReferenceDataGroup(data=reference_data, unit=reference_group.unit)


### Utility functions for filter operations ###
def drop_specified_columns(
    reference_data: pd.DataFrame, columns_to_remove: list[str]
) -> pd.DataFrame:
    """
    Drop specified columns from the DataFrame.
    Args:
        reference_data: The input DataFrame.
        columns_to_remove: List of column names to remove.
    Returns:
        DataFrame with specified columns removed.
    """
    ref_df = reference_data.copy()

    columns_to_filter = columns_to_remove
    if columns_to_filter:
        columns_to_filter = [col.strip().lower() for col in columns_to_filter]
        ref_df = ref_df.drop(
            columns=[col for col in ref_df.columns if col.lower() in columns_to_filter],
            errors="ignore",
        )

    return ref_df


# def filter_by_time_range(
#     reference_data: pd.DataFrame,
#     time_col: str,
#     start_time: str,
#     end_time: str,
# ) -> pd.DataFrame:
#     """
#     Filters a DataFrame to include only rows within the specified start and end time.
#     Args:
#         reference_data: The input DataFrame.
#         time_col: Column name containing time data.
#         start_time: Start time in ISO format (optional).
#         end_time: End time in ISO format (optional).
#     Returns:
#         Filtered DataFrame.
#     """
#     ref_df = reference_data.copy()
#     ref_df[time_col] = pd.to_datetime(ref_df[time_col])
#     if start_time:
#         start_ts = pd.to_datetime(start_time).value
#         ref_df = ref_df[ref_df[time_col].astype("int64") >= start_ts]
#     if end_time:
#         end_ts = pd.to_datetime(end_time).value
#         ref_df = ref_df[ref_df[time_col].astype("int64") <= end_ts]

#     return ref_df


def filter_by_attributes_rules(
    reference_data: pd.DataFrame,
    required_non_null: list[str],
    invalid_values_per_col: dict[str, list[Any]],
) -> pd.DataFrame:
    """
    Drop rows from the DataFrame based on:
    - Non-null requirement in certain columns
    - Forbidden values in certain columns

    Args:
        reference_data: The input DataFrame.
        required_non_null: Columns that must not have NaN.
        invalid_values_per_col: Dict mapping column names to a list of disallowed values.
    Returns:
        Filtered DataFrame.
    """
    ref_df = reference_data.copy()

    if required_non_null:
        ref_df = ref_df.dropna(subset=required_non_null)

    if invalid_values_per_col:
        for col, bad_values in invalid_values_per_col.items():
            ref_df = ref_df[~ref_df[col].isin(bad_values)]

    return ref_df
