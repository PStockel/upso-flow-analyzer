"""Assets for dataset generation pipeline."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, Output, asset

from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_dataframe_from_file,
    save_reference_data,
)
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.configs import (
    PreprocessingConfig,
    TestReferenceConfig,
)
from flowanalyzer.datasets.ops.datasetmetadata import (
    DatasetMetadata,
    load_or_create_dataset_metadata,
    save_dataset_metadata,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_sensor_files
from flowanalyzer.datasets.ops.utils import (
    get_dataset_config,
)
from flowanalyzer.fingerprint.configs import NormalizationParametersConfig
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.utils.filenames import Dirnames, Jobnames
from flowanalyzer.utils.ioutils import get_max_batch_size


@asset(
    required_resource_keys={"dataset_pipeline_config"},
    group_name="dataset_generation",
)
def dataset_normalization_parameters(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    config: NormalizationParametersConfig,
):
    """Asset to create normalization parameters for EMAT sensor dataset."""

    cleaning_config = context.resources.dataset_pipeline_config.get_cleaning_config()
    sampling_config = context.resources.dataset_pipeline_config.get_sampling_config()
    measurements_config = context.resources.dataset_pipeline_config.get_load_measurements_config()

    with sensor_files[-1].open_hdf5() as file:
        keys = list(file["state_data"].keys())
        bscan = file["state_data"][keys[0]]
        bscan_memory = int(np.prod(bscan.shape)) * len(keys) * 32  # 32 bytes for complex

    batch_size = get_max_batch_size(
        bscan_memory=bscan_memory,
        device_type="cpu",
    )

    if batch_size < len(sensor_files):
        context.log.warning(
            f"Reducing batch size from {len(sensor_files)} to {batch_size} due to memory "
            f"constraints.",
        )

    sensor_files_sampled = random.sample(sensor_files, batch_size)  # TODO Replace this fix

    bscans_loaded = load_bscans_from_file_list(
        sensor_files=sensor_files_sampled,
        measurements_to_load=measurements_config.measurements_to_load,
        logger=context.log,
    )

    bscans_cleaned = clean_emat_sensor_data(
        logger=context.log,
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

    normalization_parameters = NormalizationParameters()

    normalization_parameters.update(
        bscans=bscans_sampled,
        update_factor=config.update_factor,
        logger=context.log,
    )

    return normalization_parameters


@asset(
    required_resource_keys={"dataset_storage", "dataset_pipeline_config"},
    group_name="dataset_generation",
)
def dataset_preprocessed(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    dataset_normalization_parameters: NormalizationParameters,
    config: PreprocessingConfig,
) -> Output[DatasetMetadata]:
    """Asset to preprocess EMAT sensor data with given NormalizationParameters."""

    if config.sub_folder not in ["train", "test", "val"]:
        raise ValueError("sub_folder must be one of 'train', 'test', or 'val'")

    dataset_name = context.resources.dataset_pipeline_config.get_dataset_name()

    cleaning_config = context.resources.dataset_pipeline_config.get_cleaning_config()
    sampling_config = context.resources.dataset_pipeline_config.get_sampling_config()
    measurements_config = context.resources.dataset_pipeline_config.get_load_measurements_config()

    dataset_config = get_dataset_config(
        sensor_files=sensor_files,
        dataset_config=context.resources.dataset_pipeline_config,
    )

    metadata = load_or_create_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=dataset_name,
        sub_dir=config.sub_folder,
        config=dataset_config,
        logger=context.log,
    )

    batch_list = [
        sensor_files[i : i + config.batch_size]
        for i in range(0, len(sensor_files), config.batch_size)
    ]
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
    return Output(
        metadata,
        metadata={
            "dataset_name": dataset_name,
            "subset": config.sub_folder,
            "num_bscans": len(metadata.logged_bscans),
        },
    )


@asset(
    required_resource_keys={"reference_output_storage", "dataset_storage"},
    group_name="dataset_generation",
)
def test_references(
    context: AssetExecutionContext,
    dataset_preprocessed: DatasetMetadata,
    config: TestReferenceConfig,
) -> dict[str, pd.DataFrame] | None:
    """Asset to load reference data and stores it in the test dataset."""

    if dataset_preprocessed.sub_dir != "test":
        context.log.info("Skipping loading references for non-test dataset")
        return {}
    else:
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
            f"Loaded {len(phase_reference)} reference data for time range"
            f" {start_time} to {stop_time} from "
            f"{Path(*[context.resources.reference_output_storage.base_path, sub_directory])!s} "
            f"with file pattern {config.filter_str}."
        )

        save_reference_data(
            data_storage=context.resources.dataset_storage,
            reference_data_dict=phase_reference,
            file_extension=".csv",
            logger=context.log,
            job_name=Path(*[dataset_preprocessed.name, dataset_preprocessed.sub_dir]),
        )

        return phase_reference
