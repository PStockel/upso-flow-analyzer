"""This module provides functions to interpolate reference data in a pandas DataFrame."""

import logging

import numpy as np
import pandas as pd

from flowanalyzer.preprocess_reference.configs import (
    CalculateFlowRateConfig,
    InterpolateConfig,
    TransformConfig,
)
from flowanalyzer.preprocess_reference.constants import OUTPUT_COLUMN_ORDER, VOLUME_UNITS
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup


def transform_reference_data(
    reference_group: ReferenceDataGroup, transform_config: TransformConfig, logger: logging.Logger
) -> pd.DataFrame:
    """
    Transform the reference DataFrame by calculating flow rates and interpolating missing values,
    according to the specified configuration parameters.
    """
    reference_data = reference_group.data
    unit = reference_group.unit
    transformed_data = reference_data.copy()

    if unit in VOLUME_UNITS:
        logger.info("Calculating flow rate based on volume data")
        if transform_config.calculate_flow_rate:
            transformed_data = calculate_flow_rate(
                transformed_data, transform_config.calculate_flow_rate
            )
    if transform_config.interpolate:
        logger.info("Applying interpolation")
        transformed_data = interpolate(logger, transformed_data, transform_config.interpolate)

    # Reorder columns
    order = [col for col in OUTPUT_COLUMN_ORDER if col in transformed_data.columns]
    transformed_data = transformed_data[order]

    if all(
        getattr(transform_config, field) is None
        for field in transform_config.__class__.model_fields
    ):
        logger.info(
            "All transform parameters are None, returning original DataFrame with sorted columns"
        )

    return transformed_data


### Utility functions for transformation operations ###
def calculate_flow_rate(
    df: pd.DataFrame, flow_rate_params: CalculateFlowRateConfig
) -> pd.DataFrame:
    """
    Calculate flow rate based on the specified volume and time columns.
    """
    volume_col = flow_rate_params.volume_column
    time_col = flow_rate_params.time_col

    if time_col not in df.columns:
        raise ValueError("DataFrame must contain specified time columns.")

    df["flowrate"] = (
        np.gradient(df[volume_col].values, df[time_col].values) * 3600
    )  # Convert to per hour
    return df


def interpolate(
    logger: logging.Logger, df: pd.DataFrame, interpolate_params: InterpolateConfig
) -> pd.DataFrame:
    """Interpolate the reference DataFrame based on the provided parameters."""
    result_df = df.copy()

    if interpolate_params.freq and interpolate_params.method:
        logger.info("Applying interpolation")
        result_df = interpolate_by_freq(
            result_df, interpolate_params.freq, interpolate_params.method
        )

    return result_df


def interpolate_by_freq(df: pd.DataFrame, freq: str, method: str) -> pd.DataFrame:
    """Resample the DataFrame by time and interpolate missing values."""
    pass
