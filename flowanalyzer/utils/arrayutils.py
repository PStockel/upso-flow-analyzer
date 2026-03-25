"""Module for handling numpy arrays"""

import numpy as np
import torch

from flowanalyzer.data.sensor.bscan import BScan


def norm_from_min_to_max(
    array: np.ndarray, min_val: float | np.ndarray, max_val: float | np.ndarray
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
    array: np.ndarray, mean: float | np.ndarray, std: float | np.ndarray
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
    array: np.ndarray, mean: float | np.ndarray, std: float | np.ndarray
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
    array: np.ndarray, min_val: float | np.ndarray, max_val: float | np.ndarray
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

    # The reference data must either be a list (single reference) or a dictionary of
    # lists (multiple references).
    mpfloop_reference_list = {} if batch and isinstance(batch[0][1], dict) else []
    camera_reference_list = []

    for _, (bscan, mpfloop_reference, camera_reference) in enumerate(batch):
        timestamps_list.append(bscan.timestamp)
        real_list.append(bscan.scan_data.real)
        imag_list.append(bscan.scan_data.imag)
        camera_reference_list.append(camera_reference)

        if isinstance(mpfloop_reference, dict):
            for key, item in mpfloop_reference.items():
                mpfloop_reference_list.setdefault(key, []).append(item)
        else:
            mpfloop_reference_list.append(mpfloop_reference)

    timestamps = np.array(timestamps_list)
    real = np.stack(real_list)
    imag = np.stack(imag_list)

    combined = np.stack([real, imag], axis=2).reshape(
        real.shape[0], real.shape[1] * 2, real.shape[2], real.shape[3]
    )

    out = {
        "timestamps": timestamps,
        "input_tensor": torch.from_numpy(combined).float(),
        "mpfloop_reference": mpfloop_reference_list,
        "camera_reference": camera_reference_list,
    }

    return out


def calculate_cosine_similarity(v1, v2):
    """
    Calculate the cosine similarity between two vectors.

    Args:
        v1 (np.ndarray): First vector.
        v2 (np.ndarray): Second vector.

    Returns:
        float: Cosine similarity between the two vectors.
    """
    corr = np.dot(v1, v2)
    if corr != 0:
        corr = corr / np.linalg.norm(v1) / np.linalg.norm(v2)
    return corr


def downsample_array(x: np.ndarray, k: int) -> np.ndarray:
    """
    Downsamples an (n,...) array by a factor of k by
    calculating the median values.

    Args:
        x: Array that is downsampled
        k: Downsample factor

    Returns:
        Downsampled array
    """

    num_samples = x.shape[0]

    m = num_samples // k
    x = x[: m * k]

    return np.nanmedian(x.reshape(m, k), axis=1)


def unpack_feature_lists(times_list: list, feature_list: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Unpack list of array objects of shape (l,n) with length k together with
    a list of corresponding timestamps, also of length k into a data array
    of shape (n*k,l) and corresponding timestamps of shape (n*k).

    Args:
        times_list: List of unix times, length of k
        feature_list: List of small ndarrays, length of k,
            shape of (l,n)

    Returns:
        Tuple with unix timestamp (shape (n*k)) and arrays (shape (n*k,l))
    """

    feature_amplitudes = np.transpose(np.concatenate(feature_list, axis=1), (1, 0))

    dt = np.min(np.diff(times_list))
    num_of_samples_per_dt = feature_list[0].shape[1]

    feature_times = np.empty((len(feature_list), num_of_samples_per_dt))

    for sample_idx in range(num_of_samples_per_dt):
        feature_times[:, sample_idx] = times_list + sample_idx * dt / num_of_samples_per_dt
    feature_times = feature_times.reshape(-1)

    return feature_times, feature_amplitudes
