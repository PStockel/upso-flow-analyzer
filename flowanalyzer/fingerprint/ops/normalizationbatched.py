"""Module for fitting normalization parameters to sensor data in batches."""

import logging
from pathlib import Path

from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import BScan, save_bscans_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.utils.filenames import Dirnames


def fit_normalization_in_batches(  # noqa: PLR0913
    data_loader: DataLoader,
    cleaning_dict: dict,
    sampling_dict: dict,
    normalization_parameters: BscanNormalizationParams,
    logger: logging.Logger,
    save: bool = False,
    data_storage: DataStorage | None = None,
    subdir: str | Path = "",
) -> tuple[BscanNormalizationParams, list[EmatSensorDataFile]]:
    """
    Preprocess bscan sensor data in batches and fit normalization parameters to this data.
    Optionally save the preprocessed data (without normalization) to the data storage.
    Preprocessing includes loading, cleaning and sampling.
    Sampled bscans will be saved to data storage per batch at
    'subdir/Dirnames.iq_cleaned/batch_{batch_idx:03d}'.

    Args:
        data_loader: DataLoader object for loading and batching raw sensor data
        cleaning_dict: Configuration for cleaning sensor data
        sampling_dict: Configuration for sampling sensor data
        normalization_parameters: Normalization parameters to be fitted
        logger: logger object for logging
        save: whether to save the preprocessed bscan sensor data
        subdir: name of the job where the preprocessed sensor data will be stored (if save=True)
        data_storage: storage to store preprocessed data to (if save=True)

    Returns:
        Updated normalization parameters and list of preprocessed bscan sensor data
    """
    preprocessed_files = []
    for batch_idx, bscans_batched in enumerate(data_loader):
        logger.info(f"Preprocessing {batch_idx} / {len(data_loader)} batches")
        logger.info(
            f"Updating Normalization Parameters with batch {batch_idx} / {len(data_loader)}"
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
        batch_subdir = (
            Path(*[subdir, Dirnames.sensor_cleaned, f"batch_{batch_idx:03d}"]) if save else subdir
        )
        if save:
            logger.info(f"Saving preprocessed bscan sensor data to {batch_subdir}")
            save_bscans_to_hdf5(
                data_storage=data_storage,
                logger=logger,
                bscans=bscans_sampled,
                subdir=batch_subdir,
            )
        for bscan in bscans_sampled:
            filepath = (
                Path(*[batch_subdir, bscan.source_file.filepath.name])
                if save
                else bscan.source_file.filepath
            )
            preprocessed_files.append(
                EmatSensorDataFile(
                    filepath=filepath,
                    storage=data_storage,
                    config_type=bscan.source_file.config_type,
                )
            )
    return normalization_parameters, preprocessed_files
