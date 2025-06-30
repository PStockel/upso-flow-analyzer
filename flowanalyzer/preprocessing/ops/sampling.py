"""This module provides functions to sample sensor data by cropping ascans and resampling bscans."""

import logging

import numpy as np

from flowanalyzer.data.sensordata.bscan import BScan


def get_resampled_bscans(  # noqa: PLR0913
    ascan_array: np.ndarray,
    ascan_stride: int = 1,
    bscan_len: int = 10,
    bscan_stride: int = 5,
    start_time: float = 0.0,
    ascan_sampling_time: float = 0.01,
    apply_mean: bool = True,
) -> list[BScan]:
    """
    Assemble bscans from the input ascan data. If `apply_mean` is True, the ascans are downsampled
    by taking the mean over the selected ascans.

    Args:
        ascan_array (numpy.ndarray): Input array of ascans with shape
                (num of measurements, num of ascans, ascan_len)
        ascan_stride (int): The stride for selecting ascans.
        bscan_len (int): The length of each bscan in ascans.
        bscan_stride (int): The stride for selecting bscans.
        start_time (float): The starting time for the first bscan.
        ascan_sampling_time (float): The time interval between ascans.
        apply_mean (bool): If True, downsample the ascans by taking the mean
    Returns:
        bscans (List[Bscan]): Assembled bscans
    """
    if (ascan_array.shape[1] - bscan_len) % ascan_stride != 0:
        logging.warning(
            "The number of ascans is not divisible by the bscan length and stride. "
            "Residual ascans will be ignored."
        )

    bscans = []
    ascan_idx = 0
    while ascan_idx + bscan_len <= ascan_array.shape[1]:
        if apply_mean:
            # downsampling to every self.ascan_stride-th ascan
            bscan_len_ = int(bscan_len // ascan_stride) * ascan_stride
            scan_data_cur = np.mean(
                ascan_array[:, ascan_idx : ascan_idx + bscan_len_, :].reshape(
                    (ascan_array.shape[0], -1, ascan_stride, ascan_array.shape[2])
                ),
                axis=2,
            )
        else:
            scan_data_cur = ascan_array[:, ascan_idx : ascan_idx + bscan_len : ascan_stride, :]
        bscans.append(
            BScan(
                scan_data=scan_data_cur,
                timestamp=ascan_idx * ascan_sampling_time + start_time,
                ascan_sampling_time=ascan_sampling_time,
            )
        )

        ascan_idx += bscan_stride

    return bscans


def sample_sensor_data(  # noqa: PLR0913
    sensor_data: list[BScan],
    ascan_stride: int,
    ascan_start: int,
    ascan_stop: int,
    bscan_len: int,
    bscan_stride: int,
    apply_mean: bool,
) -> list[BScan]:
    """
    Sample sensor data by cropping the ascans and resampling the bscans.

    Args:
        sensor_data: List of BScan objects containing the scan data.
        ascan_stride: The stride for selecting ascans.
        ascan_start: Start index for cropping ascans
        ascan_stop: Stop index for cropping ascans, -1 means till the end
        bscan_len: The length of each bscan to be sampled.
        bscan_stride: The stride for selecting bscans.
        apply_mean: If True, downsample the ascans by taking the mean over the selected ascans.

    Returns:
        List of BScan objects with resampled data.
    """
    ascan_array = get_ascan_array(sensor_data)
    ascan_array_cropped = crop_ascan_array(
        ascan_array=ascan_array, ascan_start=ascan_start, ascan_stop=ascan_stop
    )
    sensor_data_resampled_list = get_resampled_bscans(
        ascan_array=ascan_array_cropped,
        ascan_stride=ascan_stride,
        bscan_len=bscan_len,
        bscan_stride=bscan_stride,
        ascan_sampling_time=sensor_data[0].ascan_sampling_time,
        start_time=sensor_data[0].timestamp,
        apply_mean=apply_mean,
    )

    for sensor_data_resampled in sensor_data_resampled_list:
        sensor_data_resampled.measurement_descriptions = sensor_data[0].measurement_descriptions

    return sensor_data_resampled_list


def get_ascan_array(sensor_data):
    """
    Convert a list of BScan objects into a 4D numpy array representing the ascans.
    The resulting array has the shape (num of measurements, num of bscans, num of ascans /
    len of bscan, ascan_len).

    Args:
        sensor_data: List of BScan objects containing the scan data.

    Returns:
        numpy.ndarray: A 4D numpy array representing the ascans in one array.
    """
    bscan_data = np.array([bscan.scan_data for bscan in sensor_data]).transpose((1, 0, 2, 3))
    ascan_array = np.array(bscan_data).reshape(
        sensor_data[0].scan_data.shape[0], -1, sensor_data[0].scan_data.shape[2]
    )
    return ascan_array


def crop_ascan_array(ascan_array: np.ndarray, ascan_start: int, ascan_stop: int):
    """
    Crop the ascan data from the bscan data based on the specified start and stop indices.

    Args:
        ascan_array: numpy.ndarray
        ascan_start: Start index for cropping ascans
        ascan_stop: Stop index for cropping ascans, -1 means till the end

    Returns:
        numpy.ndarray: Cropped ascan data from given time indices.
    """
    if ascan_start < 0 or ascan_stop < ascan_start:
        raise ValueError(
            f"Invalid start and stop indices for cropping ascans. {ascan_start =}, {ascan_stop = }"
        )
    ascan_array_cropped = ascan_array[:, :, ascan_start:ascan_stop]
    return ascan_array_cropped
