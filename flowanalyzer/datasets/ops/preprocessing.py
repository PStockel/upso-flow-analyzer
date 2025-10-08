"""Preprocessing operations for dataset generation"""

import logging
from pathlib import Path
from typing import Optional

from flowanalyzer.backbone.configs import LoadMeasurementsConfig
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list, save_bscans_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.configs import CleaningConfig, SamplingConfig
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data


def preprocess_sensor_files(  # noqa: PLR0913
    sensor_files: list[EmatSensorDataFile],
    dataset_name: str,
    measurements_config: LoadMeasurementsConfig,
    cleaning_config: CleaningConfig,
    sampling_config: SamplingConfig,
    dataset_normalization_parameters: NormalizationParameters,
    output_storage: DataStorage,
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
        sub_folder (str, optional): Subfolder to save the data in. Defaults to None.
        logger (logging.Logger, optional): Logger for logging messages. Defaults to None.

    Returns:
        list: List of preprocessed BScans.
    """
    bscans_loaded = load_bscans_from_file_list(
        sensor_files=sensor_files,
        measurements_to_load=measurements_config.measurements_to_load,
        sampling_factor=1,  # TODO: make configurable?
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
    save_bscans_to_hdf5(
        data_storage=output_storage,
        logger=logger,
        bscans=bscans_normalized,
        subdir=Path(*[dataset_name, sub_folder]),
    )
    return bscans_normalized
