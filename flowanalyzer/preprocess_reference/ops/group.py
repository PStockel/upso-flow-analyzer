"""This module provides functions to group reference data based on specified time group."""

import logging
from typing import Callable, Union

import pandas as pd

from flowanalyzer.preprocess_reference.configs import GroupConfig


def group_reference_data(
    reference_data: pd.DataFrame, grouping_config: GroupConfig, prefix: str, logger: logging.Logger
) -> dict[str, pd.DataFrame]:
    """
    Split the reference DataFrame into multiple DataFrames grouped by time.
    Args:
        reference_data: The DataFrame to be grouped.
        grouping_config: Configuration parameters for grouping.
            - time_column: The column to group by.
            - time_group: The time group to use (e.g., 'year', 'year-month', 'year-month-day').
        prefix: Prefix to be added to the time group keys (e.g., "{well_name}_{well_type}").
        logger: Logger for logging information.
    Returns:
        dict[str, pd.DataFrame]:
            Dictionary mapping group keys (as strings) to DataFrames.
            The keys are formatted as "{prefix}_{year-month-day}" or similar based on time_group.
    """
    result_df = reference_data.copy()

    if grouping_config.time_column and grouping_config.time_group:
        logger.info(f"Grouping by {grouping_config.time_group}")
        return group_by_time(
            result_df, grouping_config.time_column, grouping_config.time_group, prefix
        )
    else:
        logger.info(
            "No grouping operations specified, returning original DataFrame as single group"
        )
        return {prefix: result_df}


### Utility functions for changing a single dataframe into multiple Dict[str, Dataframe] ###
def group_by_time(
    reference_data: pd.DataFrame,
    time_col: str,
    time_group: str,
    group_prefix: str,
) -> dict[str, pd.DataFrame]:
    """Group DataFrame by time (year, month, day), well name and type, with string keys."""
    ref_df = reference_data.copy()
    ref_df[time_col] = pd.to_datetime(ref_df[time_col])
    if time_group == "year_month_day":
        return group_by_columns(
            ref_df,
            lambda df: [
                f"{group_prefix}_{year:04d}-{month:02d}-{day:02d}"
                for year, month, day in zip(
                    df[time_col].dt.year, df[time_col].dt.month, df[time_col].dt.day
                )
            ],
        )
    elif time_group == "year_month":
        return group_by_columns(
            ref_df,
            lambda df: [
                f"{group_prefix}_{year:04d}-{month:02d}"
                for year, month in zip(df[time_col].dt.year, df[time_col].dt.month)
            ],
        )
    elif time_group == "year":
        return group_by_columns(
            ref_df, lambda df: [f"{group_prefix}_{year:04d}" for year in df[time_col].dt.year]
        )
    else:
        raise ValueError(f"Unsupported group operation: {time_group}")


def group_by_columns(
    dfs: Union[pd.DataFrame, list[pd.DataFrame]],
    group_keys: Union[str, list[str], Callable[[pd.DataFrame], Union[pd.Series, list[str]]]],
) -> dict[str, pd.DataFrame]:
    """
    Group one or more DataFrames using specified column names or a custom grouping function.

    Returns:
        dict[str, pd.DataFrame]: Dictionary mapping group keys (as strings) to DataFrames.
    """
    result: dict[str, pd.DataFrame] = {}

    if isinstance(dfs, pd.DataFrame):
        dfs = [dfs]

    for df in dfs:
        df_copy = df.copy()
        if callable(group_keys):
            keys = group_keys(df_copy)
            if not isinstance(keys, pd.Series):
                keys = pd.Series(keys, index=df_copy.index)
            df_copy["_group_key"] = keys
            group_obj = df_copy.groupby("_group_key")
        else:
            group_obj = df_copy.groupby(group_keys)

        for key, group_df in group_obj:
            result[str(key)] = group_df.drop(columns=["_group_key"], errors="ignore")

    return result
