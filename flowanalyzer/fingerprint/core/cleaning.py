"""Cleaning functions for EMAT sensor data."""

from logging import Logger

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from flowanalyzer.data.sensor.bscan import BScan


def clean_emat_sensor_data(
    logger: Logger,
    bscans: list[BScan],
    interpolate: bool = False,
    interpolation_type: str = "mean",
) -> list[BScan]:
    """
    Clean EMAT sensor data by checking for NaN values and optionally interpolating them.
    The type of interpolation can be either 'mean', 'zeros' or method defined in
    scipy.interpolate.RegularGridInterpolator.

    Args:
        logger: Logger instance for warnings and infos
        bscans: List of BScan objects containing scan_data data.
        interpolate: Boolean indicating whether to interpolate NaN values.
        interpolation_type: Type of interpolation to use if interpolate is True.
            Possible options: 'mean', 'zeros', 'linear', 'nearest', 'slinear',
            'cubic', and 'quintic'

    Returns:
        list[BScan]: Cleaned list of BScan objects with NaN values handled.
    """

    bscans_cleaned = []

    for bscan in bscans:
        if (bscan.scan_data is None) or (bscan.scan_data.size == 0):
            logger.warning("No scan_data found in bscan. Current bscan is skipped.")
            continue

        if not isinstance(bscan.timestamp, float):
            logger.warning(
                f"Timestamp data is of type {type(bscan.timestamp)} and not of float type."
                f"Attempting to cast to float."
            )
            try:
                bscan.timestamp = bscan.timestamp.astype(float)
            except Exception:
                logger.warning(
                    f"Float type casting unsuccessful. Bscan at {bscan.timestamp} is skipped."
                )
                continue

        if not np.issubdtype(bscan.scan_data.dtype, np.complexfloating):
            logger.warning(
                f"Scan_data is of type {bscan.scan_data.dtype} and not of complex type. "
                f"Attempting to cast to complex."
            )
            try:
                bscan.scan_data = bscan.scan_data.astype(complex)
            except Exception:
                logger.warning(
                    f"Complex type casting unsuccessful. Bscan at {bscan.timestamp} is skipped."
                )
                continue

        scan_data_cleaned = bscan.scan_data.copy()
        scan_data_cleaned[np.isinf(scan_data_cleaned)] = np.nan

        if np.isnan(scan_data_cleaned).any():
            num_nan_ascans = np.sum(np.isnan(scan_data_cleaned).any(axis=(0, 2)))
            logger.warning(f"{num_nan_ascans} NaN ascan(s) found in bscan at {bscan.timestamp}.")

            if interpolate:
                logger.info(
                    f"Interpolating NaN values in scan_data of bscan at timestamp "
                    f"{bscan.timestamp}. NaNs will be replaced with interpolated values "
                    f"({interpolation_type = })."
                )

                scan_data_cleaned = interpolate_nans(
                    logger=logger,
                    scan_data=scan_data_cleaned,
                    interpolation_type=interpolation_type,
                )

            else:
                logger.warning(
                    f"NaN values found in scan_data of bscan at timestamp "
                    f"{bscan.timestamp}. NaNs are kept."
                )

        bscan_cleaned = BScan(
            timestamp=bscan.timestamp,
            scan_data=scan_data_cleaned,
            ascan_sampling_time=bscan.ascan_sampling_time,
            source_file=bscan.source_file,
            measurement_names=bscan.measurement_names,
        )

        bscans_cleaned.append(bscan_cleaned)

    return bscans_cleaned


def interpolate_nans(logger: Logger, scan_data: np.ndarray, interpolation_type) -> np.ndarray:
    """
    Interpolate NaN values in a scan_data using RegularGridInterpolator.

    Args:
        logger: Logger instance for warnings and infos
        scan_data: A 3D numpy array representing the scan_data data with NaN values.
        interpolation_type: The type of interpolation to use for RegularGridInterpolator.
            Possible options: 'linear', 'nearest', 'slinear', 'cubic', and 'quintic'

    Returns:
        np.ndarray: A 3D numpy array with NaN values replaced by interpolated values.
    """

    if interpolation_type == "mean":
        col_mean = np.nanmean(scan_data, axis=1)
        nan_idxs = np.where(np.isnan(scan_data))
        scan_data[nan_idxs] = col_mean[(nan_idxs[0], nan_idxs[2])]

    elif interpolation_type == "zeros":
        nan_idxs = np.where(np.isnan(scan_data))
        scan_data[nan_idxs] = 0.0

    elif interpolation_type in ["linear", "nearest", "slinear", "cubic", "quintic"]:
        for measurement_idx in range(scan_data.shape[0]):
            current_scan_data = scan_data[measurement_idx, :, :]
            scan_nan_indices = np.argwhere(np.isnan(current_scan_data))
            valid_mask_samples = np.argwhere(~np.isnan(current_scan_data).any(axis=1)).reshape(-1)

            indices_samples = np.linspace(
                0, current_scan_data.shape[0] - 1, current_scan_data.shape[0]
            )
            indices_ascan = np.linspace(
                0, current_scan_data.shape[1] - 1, current_scan_data.shape[1]
            )

            interpolator = RegularGridInterpolator(
                (indices_samples[valid_mask_samples], indices_ascan),
                current_scan_data[valid_mask_samples, :],
                method=interpolation_type,
            )

            current_scan_data[np.isnan(current_scan_data)] = interpolator(scan_nan_indices)

    else:
        logger.warning(f"Interpolation type {interpolation_type} not supported. NaNs are kept.")

    return scan_data
