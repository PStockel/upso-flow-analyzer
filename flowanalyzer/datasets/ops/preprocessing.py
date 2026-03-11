"""Preprocessing operations for dataset generation"""

import logging
from pathlib import Path

import pandas as pd

from dagster import OpExecutionContext, op
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list, save_bscans_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.data.temperature.openmeteo_temperature import (
    add_temperature_to_bscans,
    fetch_temperature_data_from_api,
)
from flowanalyzer.datasets.configs import BatchDatasetConfig, DatasetPipelineConfig
from flowanalyzer.datasets.ops.datasetmetadata import (
    DatasetMetadata,
    load_or_create_dataset_metadata,
    save_dataset_metadata,
)
from flowanalyzer.datasets.ops.utils import get_batch_list, get_dataset_config_dict
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.sampling import sample_emat_sensor_data
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.ioutils import check_batch_size_for_file


def preprocess_sensor_files(
    sensor_files: list[EmatSensorDataFile],
    dataset_name: str,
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

    Args:
        sensor_files (list[EmatSensorDataFile]): List of EMAT sensor data files to preprocess.
        dataset_name (str): Name of the dataset.
        measurements_config (LoadMeasurementsConfig): Configuration for loading measurements.
        cleaning_config (CleaningConfig): Configuration for cleaning the data.
        sampling_config (SamplingConfig): Configuration for sampling the data.
        dataset_normalization_parameters (BscanNormalizationParams): Normalization parameters.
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

    save_bscans_to_hdf5(
        data_storage=output_storage,
        logger=logger,
        bscans=bscans_normalized,
        subdir=Path(*[dataset_name, sub_folder, Dirnames.iq_cleaned]),
    )
    return bscans_normalized


@op(required_resource_keys={"dataset_storage", "dataset_pipeline_config"})
def preprocess_dataset_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    dataset_normalization_parameters: BscanNormalizationParams,
    config: BatchDatasetConfig,
) -> DatasetMetadata:
    """Preprocess EMAT sensor data with given BscanNormalizationParams.

    This op preprocesses sensor files in batches, applying cleaning, sampling,
    and normalization, then saves the results to storage.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to preprocess.
        dataset_normalization_parameters: Normalization parameters to apply.
        config: Configuration for batch processing (train/test/validation).

    Returns:
        DatasetMetadata object containing information about the preprocessed dataset.

    Raises:
        ValueError: If sub_folder is not train_dataset, test_dataset, or validation_dataset.
        ValueError: If sensor_files list is empty.
    """
    # Validate sub_folder first (config validation)
    if config.sub_folder not in [
        Dirnames.train_dataset,
        Dirnames.test_dataset,
        Dirnames.validation_dataset,
    ]:
        raise ValueError(
            f"sub_folder must be one of '{Dirnames.train_dataset}', "
            f"'{Dirnames.test_dataset}', or '{Dirnames.validation_dataset}'"
        )

    # validate input data
    if not sensor_files:
        raise ValueError("Cannot preprocess dataset: sensor_files list is empty")

    preprocessing_config: DatasetPipelineConfig = context.resources.dataset_pipeline_config
    dataset_name = preprocessing_config.get_dataset_name()

    cleaning_config = preprocessing_config.get_cleaning_config()
    sampling_config = preprocessing_config.get_sampling_config()
    measurements_config = preprocessing_config.get_load_measurements_config()
    tempdata_config = preprocessing_config.get_temperature_data_config()

    dataset_config = get_dataset_config_dict(
        sensor_files=sensor_files,
        dataset_config=preprocessing_config,
    )

    metadata = load_or_create_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=dataset_name,
        sub_dir=config.sub_folder,
        config=dataset_config,
        logger=context.log,
    )

    if tempdata_config.enable_temperature_correction:
        temperature_data = fetch_temperature_data_from_api(
            start_time=sensor_files[0].unix_timestamp,
            stop_time=sensor_files[-1].unix_timestamp,
            latitude=tempdata_config.latitude,
            longitude=tempdata_config.longitude,
            logger=context.log,
        )
    else:
        temperature_data = None

    batch_size = check_batch_size_for_file(
        sensor_files=sensor_files,
        measurements_to_load=measurements_config.measurements_to_load,
        batch_size_in=preprocessing_config.batch_size,
        cleaned=False,
        logger=context.log,
    )

    batch_list = get_batch_list(sensor_files, batch_size)

    for batch_index, batch_files in enumerate(batch_list):
        context.log.info(f"Processing batch {batch_index + 1} of {len(batch_list)}")
        batch_bscans = preprocess_sensor_files(
            sensor_files=batch_files,
            dataset_name=dataset_name,
            measurements_config=measurements_config,
            cleaning_config=cleaning_config,
            sampling_config=sampling_config,
            dataset_normalization_parameters=dataset_normalization_parameters,
            output_storage=context.resources.dataset_storage,
            temperature_data=temperature_data,
            sub_folder=config.sub_folder,
            logger=context.log,
        )
        processed_bscans = pd.concat(
            [pd.DataFrame([bscan.to_dict() for bscan in batch_bscans])],
            ignore_index=True,
        )

        metadata.update(
            logged_bscans=processed_bscans,
            run_id=context.run_id,
        )

        save_dataset_metadata(
            dataset_metadata=metadata, dataset_storage=context.resources.dataset_storage
        )

    context.log.info(
        f"Preprocessed {len(metadata.logged_bscans)} BScans for dataset '{dataset_name}' "
        f"in subset '{config.sub_folder}'."
    )
    return metadata
