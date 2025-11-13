"""Preprocessing operations for dataset generation"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list, save_bscans_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.ops.temperature_data import add_temperature_to_bscans
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.utils.filenames import Dirnames


def preprocess_sensor_files(  # noqa: PLR0913
    sensor_files: list[EmatSensorDataFile],
    dataset_name: str,
    measurements_config: LoadMeasurementsConfig,
    cleaning_config: CleaningConfig,
    sampling_config: SamplingConfig,
    dataset_normalization_parameters: NormalizationParameters,
    output_storage: DataStorage,
    temperature_data: Optional[pd.DataFrame] = None,
    sub_folder: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
):
    """Preprocess EMAT sensor data files.
    The preprocessing includes loading, cleaning, sampling, normalizing, and saving the data.

    Args:
        sensor_files (list[EmatSensorDataFile]): List of EMAT sensor data files to preprocess.
        dataset_name (str): Name of the dataset.
        measurements_config (LoadMeasurementsConfig): Configuration for loading measurements.
        cleaning_config (CleaningConfig): Configuration for cleaning the data.
        sampling_config (SamplingConfig): Configuration for sampling the data.
        dataset_normalization_parameters (NormalizationParameters): Normalization parameters.
        output_storage (DataStorage): Data storage to save the preprocessed data.
        temperature_data (pd.DataFrame, optional): Temperature data for correction.
            Defaults to None.
        sub_folder (str, optional): Subfolder to save the data in. Defaults to None.
        logger (logging.Logger, optional): Logger for logging messages. Defaults to None.

    Returns:
        list: List of preprocessed BScans.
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
    bscans_normalized = normalize_emat_sensor_data(
        bscans=bscans_sampled,
        normalization_parameters=dataset_normalization_parameters,
        logger=logger,
    )

    if temperature_data is not None:
        bscans_normalized = add_temperature_to_bscans(
            bscans=bscans_normalized,
            temperature_data=temperature_data,
            logger=logger,
        )

    save_bscans_to_hdf5(
        data_storage=output_storage,
        logger=logger,
        bscans=bscans_normalized,
        subdir=Path(*[dataset_name, sub_folder, Dirnames.iq_cleaned]),
    )
    return bscans_normalized
