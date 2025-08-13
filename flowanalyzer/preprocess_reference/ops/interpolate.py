"""This module provides functions to interpolate reference data in a pandas DataFrame."""

import logging

import pandas as pd

from flowanalyzer.preprocess_reference.configs import (
    InterpolateConfig,
)


def interpolate_reference_data(
    logger: logging.Logger,
    reference_data: pd.DataFrame,
    interpolate_params: InterpolateConfig,
) -> pd.DataFrame:
    """Interpolate the reference DataFrame based on the provided parameters."""
    result_df = reference_data.copy()

    if interpolate_params.freq and interpolate_params.method:
        logger.info("Applying interpolation")
        result_df = interpolate(result_df, interpolate_params.freq, interpolate_params.method)
    elif interpolate_params.freq is not None:
        logger.warning(
            "Interpolation method is None, but frequency is set."
            "Provide a method to perform interpolation."
            "Returning original DataFrame."
        )
    elif interpolate_params.method is not None:
        logger.warning(
            "Interpolation frequency is None, but method is set."
            "Provide a frequency to perform interpolation."
            "Returning original DataFrame."
        )
    else:
        logger.info("All interpolation parameters are None, returning original DataFrame")

    return result_df


### Utility functions for interpolation operations ###
def interpolate(df: pd.DataFrame, freq: str, method: str) -> pd.DataFrame:
    """Resample the DataFrame by time and interpolate missing values."""
    # TODO: implement interpolation logic
    pass
