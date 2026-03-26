"""Ops for loading reference data for test datasets."""

from pathlib import Path

import polars as pl

from dagster import OpExecutionContext, op
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_dataframe_from_file,
    save_reference_data,
)
from flowanalyzer.datasets.configs import TestReferenceConfig
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata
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
        job_name=Path(*[dataset_preprocessed.name, dataset_preprocessed.sub_dir]),
        sub_directory=Dirnames.cleaned_reference,
    )

    return phase_reference
