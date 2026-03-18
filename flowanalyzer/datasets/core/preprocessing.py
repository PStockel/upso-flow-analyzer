"""Preprocessing functions for EMAT sensor data for dataset generation."""

import logging
from pathlib import Path

import pandas as pd

from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list, save_bscans_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.data.temperature.openmeteo_temperature import add_temperature_to_bscans
from flowanalyzer.datasets.core.datasetmetadata import build_version_dir
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.sampling import sample_emat_sensor_data
from flowanalyzer.utils.filenames import Dirnames


def preprocess_sensor_files(
    sensor_files: list[EmatSensorDataFile],
    dataset_name: str,
    dataset_version: int,
    measurements_config: LoadMeasurementsConfig,
    cleaning_config: CleaningConfig,
    sampling_config: SamplingConfig,
    dataset_normalization_parameters: BscanNormalizationParams,
    output_storage: DataStorage,
    temperature_data: pd.DataFrame | None = None,
    sub_folder: str | None = None,
    logger: logging.Logger | None = None,
):
    """Preprocess EMAT sensor data files.

    The preprocessing includes loading, cleaning, sampling, normalizing, and saving the data.
    Data is stored under a versioned path: ``{dataset_name}/v{dataset_version}/{sub_folder}/...``.

    Args:
        sensor_files: List of EMAT sensor data files to preprocess.
        dataset_name: Name of the dataset.
        dataset_version: Version number of the dataset.
        measurements_config: Configuration for loading measurements.
        cleaning_config: Configuration for cleaning the data.
        sampling_config: Configuration for sampling the data.
        dataset_normalization_parameters: Normalization parameters.
        output_storage: Data storage to save the preprocessed data.
        temperature_data: Temperature data for correction. Defaults to None.
        sub_folder: Subfolder to save the data in. Defaults to None.
        logger: Logger for logging messages. Defaults to None.

    Returns:
        List of preprocessed BScans.
    """
    bscans_loaded = load_bscans_from_file_list(
        sensor_files=sensor_files,
        measurements_to_load=measurements_config.measurements_to_load,
        logger=logger,
    )
    bscans_cleaned = clean_emat_sensor_data(
        logger=logger,
        bscans=bscans_loaded,
        interpolate=cleaning_config.interpolate,
        interpolation_type=cleaning_config.interpolation_type,
    )
    bscans_sampled = sample_emat_sensor_data(
        bscans=bscans_cleaned,
        ascan_start=sampling_config.ascan_start,
        ascan_stop=sampling_config.ascan_stop,
        a_scan_stride=sampling_config.a_scan_stride,
        num_of_partitions=sampling_config.num_of_partitions,
    )
    bscans_normalized = dataset_normalization_parameters.apply(
        data=bscans_sampled,
        logger=logger,
    )

    if temperature_data is not None:
        bscans_normalized = add_temperature_to_bscans(
            bscans=bscans_normalized,
            temperature_data=temperature_data,
            logger=logger,
        )

    version_dir = build_version_dir(dataset_version)
    save_bscans_to_hdf5(
        data_storage=output_storage,
        logger=logger,
        bscans=bscans_normalized,
        subdir=Path(dataset_name, version_dir, sub_folder, Dirnames.iq_cleaned),
    )
    return bscans_normalized
