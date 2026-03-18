"""Preprocessing operations for dataset generation"""

import pandas as pd

from dagster import OpExecutionContext, op
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.data.temperature.openmeteo_temperature import (
    fetch_temperature_data_from_api,
)
from flowanalyzer.datasets.configs import BatchDatasetConfig, DatasetPipelineConfig
from flowanalyzer.datasets.core.datasetmetadata import (
    DatasetMetadata,
    load_or_create_dataset_metadata,
    save_dataset_metadata,
)
from flowanalyzer.datasets.core.preprocessing import preprocess_sensor_files
from flowanalyzer.datasets.core.utils import get_batch_list, get_dataset_config_dict
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.ioutils import check_batch_size_for_file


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
    if config.sub_folder not in {
        Dirnames.train_dataset,
        Dirnames.test_dataset,
        Dirnames.validation_dataset,
    }:
        raise ValueError(
            f"sub_folder must be one of '{Dirnames.train_dataset}', "
            f"'{Dirnames.test_dataset}', or '{Dirnames.validation_dataset}'"
        )

    # validate input data
    if not sensor_files:
        raise ValueError("Cannot preprocess dataset: sensor_files list is empty")

    preprocessing_config: DatasetPipelineConfig = context.resources.dataset_pipeline_config
    dataset_name = preprocessing_config.get_dataset_name()
    dataset_version = preprocessing_config.get_dataset_version()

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
        version=dataset_version,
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

    batch_list = get_batch_list(items=sensor_files, batch_size=batch_size)

    for batch_index, batch_files in enumerate(batch_list):
        context.log.info(f"Processing batch {batch_index + 1} of {len(batch_list)}")
        batch_bscans = preprocess_sensor_files(
            sensor_files=batch_files,
            dataset_name=dataset_name,
            dataset_version=metadata.version,
            measurements_config=measurements_config,
            cleaning_config=cleaning_config,
            sampling_config=sampling_config,
            dataset_normalization_parameters=dataset_normalization_parameters,
            output_storage=context.resources.dataset_storage,
            temperature_data=temperature_data,
            sub_folder=config.sub_folder,
            logger=context.log,
        )
        processed_bscans = pd.DataFrame([bscan.to_dict() for bscan in batch_bscans])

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
