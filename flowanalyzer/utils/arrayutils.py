"""Module for handling numpy arrays"""

from typing import Union

import numpy as np


def norm_from_min_to_max(
    array: np.ndarray, min_val: Union[float, np.ndarray], max_val: Union[float, np.ndarray]
) -> np.ndarray:
    """
    Rescale the input array between min_val and max_val.

    Args:
        array: input array to be rescaled
        min_val: floor value of rescaled array
        max_val: ceiling value of rescaled array

    Returns:
        np.ndarray: rescaled array with values between min_val and max_val
    """

    return (array - min_val) / (max_val - min_val)


def norm_to_standard(
    array: np.ndarray, mean: Union[float, np.ndarray], std: Union[float, np.ndarray]
) -> np.ndarray:
    """
    Rescale the input array to have zero mean and unit variance.

    Args:
        array: input array to be rescaled
        mean: mean value to center the array
        std: standard deviation value to scale the array

    Returns:
        np.ndarray: rescaled array with zero mean and unit variance
    """

    return (array - mean) / std


def denorm_from_standard(
    array: np.ndarray, mean: Union[float, np.ndarray], std: Union[float, np.ndarray]
) -> np.ndarray:
    """
    Rescale the input array from zero mean and unit variance back to its original scale.

    Args:
        array: input array to be rescaled
        mean: mean value to center the array
        std: standard deviation value to scale the array

    Returns:
        np.ndarray: rescaled array with original values
    """
    return array * std + mean


def denorm_from_min_to_max(
    array: np.ndarray, min_val: Union[float, np.ndarray], max_val: Union[float, np.ndarray]
) -> np.ndarray:
    """
    Rescale the input array back to its original scale.

    Args:
        array: input array to be rescaled
        min_val: floor value of original array
        max_val: ceiling value of original array

    Returns:
        np.ndarray: rescaled array with values between min_val and max_val
    """

    return array * (max_val - min_val) + min_val
