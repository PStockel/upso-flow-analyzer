"""This module provides functions to interpolate reference data in a pandas DataFrame."""

import logging

import numpy as np
import pandas as pd

from flowanalyzer.preprocess_reference.configs import TransformConfig
from flowanalyzer.preprocess_reference.constants import OUTPUT_COLUMN_ORDER, VOLUME_UNITS
from flowanalyzer.preprocess_reference.models import ReferenceDataGroup


def transform_reference_data(
    reference_group: ReferenceDataGroup, transform_config: TransformConfig, logger: logging.Logger
) -> pd.DataFrame:
    """
    Transform the reference DataFrame by calculating flow rates and interpolating missing values,
    according to the specified configuration parameters.
    Args:
        reference_group: The data group containing the DataFrame and its unit.
        transform_config: Configuration parameters for transformation operations.
            - calculate_flow_rate: Configuration for calculating flow rates.
            - interpolate: Configuration for interpolating missing values.
        logger: Logger for logging information during the transformation process.
    """
    reference_data = reference_group.data.copy()
    unit = reference_group.unit

    if unit in VOLUME_UNITS and transform_config.calculate_flow_rate:
        logger.info("Calculating flow rate based on volume data")
        reference_data = calculate_flow_rate(
            reference_data=reference_data,
            volume_column=transform_config.calculate_flow_rate.volume_column,
            time_column=transform_config.calculate_flow_rate.time_column,
        )
    if transform_config.interpolate:
        logger.info("Applying interpolation")
        reference_data = interpolate(
            reference_data=reference_data,
            frequency=transform_config.interpolate.frequency,
            method=transform_config.interpolate.method,
            logger=logger,
        )

    # Reorder columns
    order = [col for col in OUTPUT_COLUMN_ORDER if col in reference_data.columns]
    reference_data = reference_data[order]

    if all(
        getattr(transform_config, field) is None
        for field in transform_config.__class__.model_fields
    ):
        logger.info(
            "All transform parameters are None, returning original DataFrame with sorted columns"
        )

    return reference_data


### Utility functions for transformation operations ###
def calculate_flow_rate(
    reference_data: pd.DataFrame, volume_column: str, time_column: str
) -> pd.DataFrame:
    """
    Calculate flow rate based on the specified volume and time columns.
    """
    if time_column not in reference_data.columns:
        raise ValueError("DataFrame must contain specified time columns.")

    reference_data["flowrate"] = (
        np.gradient(reference_data[volume_column].values, reference_data[time_column].values) * 3600
    )  # Convert to per hour
    return reference_data


def interpolate(
    reference_data: pd.DataFrame,
    frequency: str,
    method: str,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Interpolate the reference DataFrame based on the provided parameters."""
    ref_df = reference_data.copy()

    logger.info("Interpolating is not yet implemented, returning original DataFrame")

    if frequency and method:
        ref_df = interpolate_by_freq(ref_df, frequency, method)

    return ref_df


def interpolate_by_freq(ref_df: pd.DataFrame, freq: str, method: str) -> pd.DataFrame:
    """Resample the DataFrame by time and interpolate missing values."""
    pass
