"""Ops for loading reference data for test datasets."""

from pathlib import Path

import polars as pl

from dagster import OpExecutionContext, op
from flowanalyzer.data.file import collect_files
from flowanalyzer.data.flow.reference import (
    load_camera_reference,
    load_cleaned_reference_dataframe_from_file,
    load_mpfloop_reference,
    save_camera_reference,
    save_mpfloop_reference,
    save_reference_data,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.configs import MPFloopReferenceConfig, TestReferenceConfig
from flowanalyzer.datasets.core.datasetmetadata import DatasetMetadata
from flowanalyzer.utils.filenames import Dirnames, Jobnames


@op(required_resource_keys={"reference_output_storage", "dataset_storage"})
def load_test_references_op(
    context: OpExecutionContext,
    dataset_preprocessed: DatasetMetadata,
    config: TestReferenceConfig,
) -> dict[str, pl.DataFrame] | None:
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

    if dataset_preprocessed.logged_bscans.is_empty():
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
        job_name=dataset_preprocessed.versioned_data_path(),
        sub_directory=Dirnames.cleaned_reference,
    )

    return phase_reference


@op(
    required_resource_keys={"mpfloop_storage", "camera_storage", "dataset_storage"},
)
def load_mpfloop_reference_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    dataset_preprocessed: DatasetMetadata,
    config: MPFloopReferenceConfig,
):
    """
    Load MPF loop reference and/or camera data and stores it in the dataset subfolder. The
    corresponding time ranges of the reference data is obtained from the 'sensor_files' parameter.

    Args:
        context: Dagster op execution context providing resources and logging
        sensor_files: List of EmatSensorDataFile objects
        dataset_preprocessed: Metadata of preprocessed dataset
        config: Parameters for reference data loading and processing
    """

    if config.laboratory_run:
        context.log.info("Laboratory measurement run detected. Fetching MPF-loop reference.")

        try:
            mpfloop_files = collect_files(
                data_storage=context.resources.mpfloop_storage,
                sub_directory="",
                filter_str=config.mpfloop_filter_str,
                file_extension=config.mpfloop_file_extension,
                logger=context.log,
            )
        except FileNotFoundError as error:
            mpfloop_files = []
            context.log.warning(error)

        try:
            camera_files = collect_files(
                data_storage=context.resources.camera_storage,
                sub_directory="",
                filter_str=config.camera_filter_str,
                file_extension=config.camera_file_extension,
                logger=context.log,
            )
        except FileNotFoundError as error:
            camera_files = []
            context.log.warning(error)

        mpfloop_reference = load_mpfloop_reference(
            mpfloop_files=mpfloop_files,
            start_time=sensor_files[0].dt_timestamp,
            stop_time=sensor_files[-1].dt_timestamp,
        )

        camera_reference = load_camera_reference(
            camera_files=camera_files,
            start_time=sensor_files[0].dt_timestamp,
            stop_time=sensor_files[-1].dt_timestamp,
        )

        save_mpfloop_reference(
            base_path=context.resources.dataset_storage.base_path,
            mpfloop_reference=mpfloop_reference,
            sub_path=dataset_preprocessed.versioned_data_path(Dirnames.laboratory_reference),
            logger=context.log,
        )

        save_camera_reference(
            base_path=context.resources.dataset_storage.base_path,
            camera_reference=camera_reference,
            sub_path=dataset_preprocessed.versioned_data_path(Dirnames.laboratory_reference),
            logger=context.log,
        )

    else:
        context.log.info(
            "No laboratory measurement run detected. Skip fetching MPF-loop reference."
        )
