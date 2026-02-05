"""Ops for dataset generation pipeline."""

from pathlib import Path

import pandas as pd
from torch.utils.data import DataLoader

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_dataframe_from_file,
    save_reference_data,
)
from flowanalyzer.data.sensor.bscan import BscanSampler, RawBscanDataset, collate_skip_none
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.data.temperature.openmeteo_temperature import fetch_temperature_data_from_api
from flowanalyzer.datasets.configs import (
    BatchDatasetConfig,
    DatasetPipelineConfig,
    TestReferenceConfig,
)
from flowanalyzer.datasets.ops.datasetmetadata import (
    DatasetMetadata,
    load_or_create_dataset_metadata,
    save_dataset_metadata,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_sensor_files
from flowanalyzer.datasets.ops.utils import get_batch_list, get_dataset_config_dict
from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches
from flowanalyzer.utils.filenames import Dirnames, Jobnames
from flowanalyzer.utils.ioutils import check_batch_size_for_bscan, check_batch_size_for_file


@op(required_resource_keys={"dataset_pipeline_config"})
def compute_normalization_parameters_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
) -> BscanNormalizationParams:
    """Compute normalization parameters for EMAT sensor dataset.

    This op fits normalization parameters from a sample of BScans in the sensor files.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to compute normalization from.

    Returns:
        BscanNormalizationParams object containing fitted normalization parameters.

    Raises:
        ValueError: If sensor_files list is empty.
    """
    if not sensor_files:
        raise ValueError("Cannot compute normalization parameters: sensor_files list is empty")

    preprocessing_config: DatasetPipelineConfig = context.resources.dataset_pipeline_config
    cleaning_config = preprocessing_config.get_cleaning_config()
    sampling_config = preprocessing_config.get_sampling_config()
    measurements_config = preprocessing_config.get_load_measurements_config()

    context.log.info(f"Computing normalization parameters from {len(sensor_files)} sensor files")

    batch_size = check_batch_size_for_bscan(
        sensor_files=sensor_files,
        measurements_to_load=measurements_config.measurements_to_load,
        batch_size_in=preprocessing_config.batch_size,
        cleaned=False,
        logger=context.log,
    )

    normalization_parameters = BscanNormalizationParams(
        metric=preprocessing_config.normalization_metric
    )
    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=measurements_config.measurements_to_load,
        logger=context.log,
    )
    sampler = BscanSampler(
        dataset=dataset,
        fraction=preprocessing_config.sampling_fraction,
    )
    data_loader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_skip_none,
    )
    normalization_parameters = fit_normalization_in_batches(
        data_loader=data_loader,
        cleaning_dict=cleaning_config.model_dump(),
        sampling_dict=sampling_config.model_dump(),
        logger=context.log,
        normalization_parameters=normalization_parameters,
    )

    context.log.info("Normalization parameters computed successfully.")
    return normalization_parameters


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

    # Then validate input data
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


@op(required_resource_keys={"reference_output_storage", "dataset_storage"})
def load_test_references_op(
    context: OpExecutionContext,
    dataset_preprocessed: DatasetMetadata,
    config: TestReferenceConfig,
) -> dict[str, pd.DataFrame] | None:
    """Load reference data and store it in the test dataset.

    This op loads reference data for test datasets based on the time range
    of the preprocessed dataset and saves it to the dataset storage.

    Args:
        context: Dagster op execution context providing resources and logging.
        dataset_preprocessed: Metadata of the preprocessed dataset.
        config: Configuration for reference data loading.

    Returns:
        Dictionary of reference dataframes by phase name, or None if not a test dataset.
    """
    if dataset_preprocessed.sub_dir != Dirnames.test_dataset:
        context.log.info("Skipping loading references for non-test dataset")
        return None

    if dataset_preprocessed.logged_bscans.empty:
        context.log.warning("Cannot load references: no BScans in preprocessed dataset")
        return None

    start_time = dataset_preprocessed.logged_bscans["timestamp"].min()
    stop_time = dataset_preprocessed.logged_bscans["timestamp"].max()

    sub_directory = Path(*[Jobnames.preprocess_reference, Dirnames.cleaned_reference])

    phase_reference = load_cleaned_reference_dataframe_from_file(
        data_storage=context.resources.reference_output_storage,
        sub_directory=sub_directory,
        file_pattern=config.filter_str,
        file_extension=config.file_extension,
        time_of_first_measurement=start_time,
        time_of_last_measurement=stop_time,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(phase_reference)} reference data for time range "
        f"{start_time} to {stop_time} from "
        f"{Path(*[context.resources.reference_output_storage.base_path, sub_directory])!s} "
        f"with file pattern {config.filter_str}."
    )

    save_reference_data(
        data_storage=context.resources.dataset_storage,
        reference_data_dict=phase_reference,
        file_extension="csv",
        logger=context.log,
        job_name=Path(*[dataset_preprocessed.name, dataset_preprocessed.sub_dir]),
    )

    return phase_reference
