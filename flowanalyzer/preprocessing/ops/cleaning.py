"""Cleaning functions for EMAT sensor data."""

import logging

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from flowanalyzer.data.sensordata.bscan import BScan


def clean_emat_sensor_data(
    bscans: list[BScan], interpolate: bool = False, interpolation_type: str = "mean"
) -> list[BScan]:
    """
    Clean EMAT sensor data by checking for NaN values and optionally interpolating them.
    The type of interpolation can be either 'mean', 'zeros' or method defined in
    scipy.interpolate.RegularGridInterpolator.

    Args:
        bscans: List of BScan objects containing scan_data data.
        interpolate: Boolean indicating whether to interpolate NaN values.
        interpolation_type: type of interpolation to use if interpolate is True.

    Returns:
        Cleaned list of BScan objects with NaN values handled.
    """

    bscans_cleaned = []

    for bscan in bscans:
        if (bscan.scan_data is None) or (bscan.scan_data.size == 0):
            logging.warning("No scan_data found in bscan. Current bscan is skipped.")
            continue

        if not isinstance(bscan.timestamp, float):
            logging.warning(
                f"Timestamp data is if type {type(bscan.timestamp)} and not of float type."
            )
            try:
                bscan.timestamp = bscan.timestamp.astype(float)
            except Exception as error_message:
                logging.warning("Could not cast timestamp to float. Current bscan is skipped.")
                logging.info(error_message)
                continue

        if not np.issubdtype(bscan.scan_data.dtype, np.complexfloating):
            logging.warning(
                f"Scan_data is of type {bscan.scan_data.dtype} and not of complex type."
            )
            try:
                bscan.scan_data = bscan.scan_data.astype(complex)
            except Exception as error_message:
                logging.warning(
                    "Could not cast timestamp to complex type. Current bscan is skipped."
                )
                logging.info(error_message)
                continue

        bscan_cleaned = bscan.scan_data.copy()
        bscan_cleaned[np.isinf(bscan_cleaned)] = np.nan

        if np.isnan(bscan_cleaned).any():
            num_nan_ascans = np.sum(np.isnan(bscan_cleaned).any(axis=(0, 2)))
            logging.warning(f"{num_nan_ascans} NaN ascan(s) found in bscan at {bscan.timestamp}.")

            if interpolate:
                logging.info(
                    f"Interpolating NaN values in scan_data of bscan at timestamp "
                    f"{bscan.timestamp}. NaNs will be replaced with interpolated values "
                    f"({interpolation_type = })."
                )

                if interpolation_type == "mean":
                    col_mean = np.nanmean(bscan_cleaned, axis=1)
                    nan_idxs = np.where(np.isnan(bscan_cleaned))
                    bscan_cleaned[nan_idxs] = col_mean[(nan_idxs[0], nan_idxs[2])]

                if interpolation_type == "zeros":
                    nan_idxs = np.where(np.isnan(bscan_cleaned))
                    bscan_cleaned[nan_idxs] = 0.0

                else:
                    bscan_cleaned = interpolate_nans(bscan_cleaned, interpolation_type)

            else:
                logging.warning(
                    f"NaN values found in scan_data of bscan at timestamp "
                    f"{bscan.timestamp}. NaNs are kept."
                )

        bscan_cleaned = BScan(
            timestamp=bscan.timestamp,
            scan_data=bscan_cleaned,
            ascan_sampling_time=bscan.ascan_sampling_time,
            measurement_descriptions=bscan.measurement_descriptions,
        )

        bscans_cleaned.append(bscan_cleaned)

    return bscans_cleaned


def interpolate_nans(bscan_with_nans: np.ndarray, interpolation_type) -> np.ndarray:
    """
    Interpolate NaN values in a scan_data using RegularGridInterpolator.

    Args:
        bscan_with_nans: A 3D numpy array representing the scan_data data with NaN values.
        interpolation_type: the type of interpolation to use for RegularGridInterpolator

    Returns:
        np.ndarray: A 3D numpy array with NaN values replaced by interpolated values.
    """

    bscan_filled = bscan_with_nans.copy()

    for measurement_idx in range(bscan_filled.shape[0]):
        scan_data_cleaned = bscan_filled[measurement_idx, :, :]
        scan_data = scan_data_cleaned.copy()
        scan_nan_indices = np.argwhere(np.isnan(scan_data))
        valid_mask_samples = np.argwhere(~np.isnan(scan_data).any(axis=1)).reshape(-1)

        indices_samples = np.linspace(0, scan_data.shape[0] - 1, scan_data.shape[0])
        indices_ascan = np.linspace(0, scan_data.shape[1] - 1, scan_data.shape[1])

        interpolator = RegularGridInterpolator(
            (indices_samples[valid_mask_samples], indices_ascan),
            scan_data[valid_mask_samples, :],
            method=interpolation_type,
        )

        scan_data_cleaned[np.isnan(scan_data)] = interpolator(scan_nan_indices)

    return bscan_filled
