"""Assets for dataset generation pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
from dagster import AssetExecutionContext, Output, asset
from torch.utils.data import DataLoader

from flowanalyzer.backbone.configs import DatasetPipelineConfig
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_dataframe_from_file,
    save_reference_data,
)
from flowanalyzer.data.sensor.bscan import BscanSampler, RawBscanDataset
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.configs import BatchDatasetConfig, TestReferenceConfig
from flowanalyzer.datasets.ops.datasetmetadata import (
    DatasetMetadata,
    load_or_create_dataset_metadata,
    save_dataset_metadata,
)
from flowanalyzer.datasets.ops.preprocessing import preprocess_sensor_files
from flowanalyzer.datasets.ops.utils import get_dataset_config_dict
from flowanalyzer.fingerprint.ops.normalization import NormalizationParameters
from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches
from flowanalyzer.utils.filenames import Dirnames, Jobnames
from flowanalyzer.utils.ioutils import get_max_batch_size


@asset(
    required_resource_keys={"dataset_pipeline_config"},
    group_name="dataset_generation",
)
def dataset_normalization_parameters(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
):
    """Asset to create normalization parameters for EMAT sensor dataset."""
    preprocessing_config: DatasetPipelineConfig = context.resources.dataset_pipeline_config
    cleaning_config = preprocessing_config.get_cleaning_config()
    sampling_config = preprocessing_config.get_sampling_config()
    measurements_config = preprocessing_config.get_load_measurements_config()
    context.log.info(
        f"Creating normalization parameters for {len(sensor_files)} BScans out of"
        f" {len(sensor_files)} sensor files."
    )

    with sensor_files[-1].open_hdf5() as file:
        keys = list(file["state_data"].keys())
        bscan = file["state_data"][keys[0]]
        bscan_memory = int(np.prod(bscan.shape)) * len(keys) * 32  # 32 bytes for complex

    batch_size = min(
        preprocessing_config.batch_size,
        get_max_batch_size(
            bscan_memory=bscan_memory,
            device_type="cpu",
        ),
    )
    if batch_size < preprocessing_config.batch_size:
        context.log.warning(
            f"Reducing batch size from {preprocessing_config.batch_size} to {batch_size} due to "
            f"memory constraints.",
        )

    normalization_parameters = NormalizationParameters(
        metric=preprocessing_config.normalization_metric
    )
    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=measurements_config.measurements_to_load,
    )
    sampler = BscanSampler(
        dataset=dataset,
        fraction=preprocessing_config.sampling_fraction,
    )
    data_loader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=lambda batch: batch,
    )
    normalization_parameters, _ = fit_normalization_in_batches(
        data_loader=data_loader,
        cleaning_dict=cleaning_config.model_dump(),
        sampling_dict=sampling_config.model_dump(),
        data_storage=None,
        subdir=context.job_name,
        logger=context.log,
        normalization_parameters=normalization_parameters,
        save=False,
    )

    return normalization_parameters


@asset(
    required_resource_keys={"dataset_storage", "dataset_pipeline_config"},
    group_name="dataset",
)
def dataset_preprocessed(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    dataset_normalization_parameters: NormalizationParameters,
    config: BatchDatasetConfig,
) -> Output[DatasetMetadata]:
    """Asset to preprocess EMAT sensor data with given NormalizationParameters."""

    if config.sub_folder not in ["train", "test", "val"]:
        raise ValueError("sub_folder must be one of 'train', 'test', or 'val'")

    preprocessing_config: DatasetPipelineConfig = context.resources.dataset_pipeline_config
    dataset_name = preprocessing_config.get_dataset_name()

    cleaning_config = preprocessing_config.get_cleaning_config()
    sampling_config = preprocessing_config.get_sampling_config()
    measurements_config = preprocessing_config.get_load_measurements_config()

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

    with sensor_files[-1].open_hdf5() as file:
        keys = list(file["state_data"].keys())
        bscan = file["state_data"][keys[0]]
        bscan_memory = int(np.prod(bscan.shape)) * len(keys) * 32  # 32 bytes for complex

    batch_size = min(
        preprocessing_config.batch_size,
        get_max_batch_size(
            bscan_memory=bscan_memory,
            device_type="cpu",
        ),
    )
    if batch_size < preprocessing_config.batch_size:
        context.log.warning(
            f"Reducing batch size from {preprocessing_config.batch_size} to {batch_size} due to "
            f"memory constraints.",
        )

    batch_list = [sensor_files[i : i + batch_size] for i in range(0, len(sensor_files), batch_size)]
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
    group_name="dataset",
)
def dataset_test_references(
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
