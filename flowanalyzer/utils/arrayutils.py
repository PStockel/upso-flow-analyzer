"""Module for handling numpy arrays"""

from typing import Union

import numpy as np
import torch

from flowanalyzer.data.sensor.bscan import BScan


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


def compose_bscans_to_two_channel_tensor(
    batch: list[BScan],
) -> dict:
    """
    Collate a list of BScan data objects into a dictionary containing the timestamps
    and batched tensor with two channels (2C, real, imag).

    Args:
        batch: List of BScan objects to collate.

    Returns:
        Dictionary with batched tensor holding the BScan data and np.ndarray holding the
            corresponding timestamps.
    """

    composed_dict = compose_bscans_to_tensor(batch=batch)
    combined = composed_dict["input_tensor"].view(
        composed_dict["input_tensor"].shape[0] * composed_dict["input_tensor"].shape[1],
        1,
        composed_dict["input_tensor"].shape[2],
        composed_dict["input_tensor"].shape[3],
    )

    out = {
        "timestamps": composed_dict["timestamps"],
        "input_tensor": combined,
    }

    return out


def compose_bscans_to_tensor(batch: list[BScan]) -> dict:
    """
    Collate a list of channeled BScan data objects into a dictionary containing the
    timestamps and batched tensor with two Nx2 channels

    Args:
        batch: List of BScan objects to collate.

    Returns:
        Dictionary with batched tensor of shape (batch_size, 2*measurements, bscan length,
        ascan length) holding the BScan data and np.ndarray holding the corresponding
        timestamps.
    """

    timestamps_list = []
    real_list = []
    imag_list = []

    for _, bscan in enumerate(batch):
        timestamps_list.append(bscan.timestamp)
        real_list.append(bscan.scan_data.real)
        imag_list.append(bscan.scan_data.imag)

    timestamps = np.array(timestamps_list)
    real = np.stack(real_list)
    imag = np.stack(imag_list)

    combined = np.stack([real, imag], axis=2).reshape(
        real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
    )

    out = {
        "timestamps": timestamps,
        "input_tensor": torch.from_numpy(combined).float(),
    }

    return out


def calculate_corration(v1, v2):
    """
    Calculate the correlation between two vectors.

    Args:
        v1 (np.ndarray): First vector.
        v2 (np.ndarray): Second vector.

    Returns:
        float: Correlation coefficient between the two vectors.
    """
    corr = np.dot(v1, v2)
    if corr != 0:
        corr = corr / np.linalg.norm(v1) / np.linalg.norm(v2)
    return corr
