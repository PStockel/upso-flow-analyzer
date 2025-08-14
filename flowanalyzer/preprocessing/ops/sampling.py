"""This module provides functions to sample sensor data by cropping ascans and resampling bscans."""

import numpy as np

from flowanalyzer.data.sensordata.bscan import BScan


def sample_emat_sensor_data(
    bscans: list[BScan],
    ascan_start: int,
    ascan_stop: int,
    a_scan_stride: int,
    num_of_partitions: int,
) -> list[BScan]:
    """
    Sample sensor data by cropping the bscans in ascan direction, striding the bscan in
    sample direction, and resample the bscans in sample direction.

    Args:
        bscans: List of BScan objects containing the scan data.
        ascan_start: Start index for cropping ascans
        ascan_stop: Stop index for cropping ascans, -1 means till the end
        a_scan_stride: Stride for the bscan in sample direction
        num_of_partitions: Number of fractional parts per bscan

    Returns:
        List of BScan objects with resampled data.
    """

    bscans_sampled = []

    for bscan in bscans:
        current_scan_data = bscan.scan_data

        current_scan_data = crop_scan_data(  # Crop bscan in ascan direction
            scan_data=current_scan_data,
            scan_start=ascan_start,
            scan_stop=ascan_stop,
        )

        current_scan_data = stride_scan_data(  # Stride bscan in sample direction
            scan_data=current_scan_data, scan_stride=a_scan_stride
        )

        current_scan_data_list = sample_scan_data(  # Resample bscan in sample direction
            scan_data=current_scan_data, num_of_partitions=num_of_partitions
        )

        time_delta = bscan.scan_data.shape[-2] * bscan.ascan_sampling_time / num_of_partitions
        bscan_sampled = [
            BScan(
                timestamp=bscan.timestamp + current_scan_data_idx * time_delta,
                scan_data=current_scan_data,
                ascan_sampling_time=bscan.ascan_sampling_time,
                source_file=bscan.source_file,
                measurement_names=bscan.measurement_names,
            )
            for current_scan_data_idx, current_scan_data in enumerate(current_scan_data_list)
        ]

        bscans_sampled.extend(bscan_sampled)

    return bscans_sampled


def crop_scan_data(scan_data: np.ndarray, scan_start: int, scan_stop: int) -> np.ndarray:
    """
    Crop the scan_data from the bscan data in ascan direction based on the specified start
    and stop indices.

    Args:
        scan_data: Input array to be cropped
        scan_start: Start index for cropping ascans
        scan_stop: Stop index for cropping ascans, -1 means till the end

    Returns:
        numpy.ndarray: Cropped bscan data from given time indices.
    """

    if scan_start < 0 or scan_stop < scan_start:
        raise ValueError(
            f"Invalid start and stop indices for cropping ascans. {scan_start =}, {scan_stop = }"
        )

    scan_data = scan_data[:, :, scan_start:scan_stop]

    return scan_data


def stride_scan_data(
    scan_data: np.ndarray,
    scan_stride: int,
) -> np.ndarray:
    """
    Applying a stride to the bscan data by skipping ascans from the input bscan data.

    Args:
        scan_data: Scan data of shape (num of measurements, num of ascans, ascan_len)
        scan_stride: ascan stride, e.g. scan_stride=2 means every second ascan is regarded

    Returns:
        np.ndarray: scan_data with stride of scan_stride
    """

    if scan_data.shape[1] % scan_stride != 0:
        raise Exception(
            f"Scan_data.shape is not divisible by stride. Got {scan_data.shape[1] = } "
            f"and {scan_stride = }."
        )

    scan_data_strided = scan_data[:, ::scan_stride, :]

    return scan_data_strided


def sample_scan_data(
    scan_data: np.ndarray,
    num_of_partitions: int,
) -> list[np.ndarray]:
    """
    Assemble new bscans from the input bscan data by partitioning.

    Args:
        scan_data: Scan data of shape (num of measurements, num of ascans, ascan_len)
        num_of_partitions: Number of partitions per scan_data

    Returns:
        List[np.ndarray]: Parts of scan_data
    """

    if scan_data.shape[1] % num_of_partitions != 0:
        raise Exception(
            f"Scan_data.shape is not divisible by partition_factor. "
            f"Got scan_data.shape: {scan_data.shape[0]} "
            f"and partition_factor: {num_of_partitions}."
        )

    len_of_partition = scan_data.shape[1] // num_of_partitions

    scan_data_sampled = [
        scan_data[:, partition_idx * len_of_partition : (partition_idx + 1) * len_of_partition, :]
        for partition_idx in range(num_of_partitions)
    ]

    return scan_data_sampled
