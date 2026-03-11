"""Module for fitting normalization parameters to sensor data in batches."""

import logging

from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.sampling import sample_emat_sensor_data


def fit_normalization_in_batches(
    data_loader: DataLoader,
    cleaning_dict: dict,
    sampling_dict: dict,
    normalization_parameters: BscanNormalizationParams,
    logger: logging.Logger,
) -> BscanNormalizationParams:
    """
    Preprocess bscan sensor data in batches and fit normalization parameters to this data.
    Preprocessing includes loading, cleaning and sampling.

    Args:
        data_loader: DataLoader object for loading and batching raw sensor data
        cleaning_dict: Configuration for cleaning sensor data
        sampling_dict: Configuration for sampling sensor data
        normalization_parameters: Normalization parameters to be fitted
        logger: logger object for logging

    Returns:
        Updated normalization parameters
    """

    logger.info("Fitting normalization parameters in batches.")
    logger.info(f"Processing {len(data_loader)} batches with batch size {data_loader.batch_size}.")
    for batch_idx, bscans_batched in enumerate(data_loader):
        if not bscans_batched:
            continue
        logger.info(f"Preprocessing {batch_idx + 1} / {len(data_loader)} batches")
        logger.info(
            f"Updating Normalization Parameters with batch {batch_idx + 1} / {len(data_loader)}"
        )
        bscans_batched: list[BScan]
        bscans_cleaned = clean_emat_sensor_data(
            logger=logger,
            bscans=bscans_batched,
            interpolate=cleaning_dict["interpolate"],
            interpolation_type=cleaning_dict["interpolation_type"],
        )
        bscans_sampled = sample_emat_sensor_data(
            bscans=bscans_cleaned,
            ascan_start=sampling_dict["ascan_start"],
            ascan_stop=sampling_dict["ascan_stop"],
            a_scan_stride=sampling_dict["a_scan_stride"],
            num_of_partitions=sampling_dict["num_of_partitions"],
        )
        normalization_parameters.update(
            data=bscans_sampled,
            logger=logger,
        )

    return normalization_parameters
