"""Ops to load dataset metadata and files for backbone model training and evaluation."""

from pathlib import Path

import polars as pl

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.constants import MPFLOOP_REFERENCE_ENCODING
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_all_sensor_files
from flowanalyzer.datasets.configs import LoadDatasetConfig
from flowanalyzer.datasets.core.datasetmetadata import (
    DatasetMetadata,
    load_dataset_metadata,
)
from flowanalyzer.utils.filenames import Dirnames, Filenames


@op(required_resource_keys={"dataset_storage"})
def get_dataset_files_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Collect and load EMAT dataset files for backbone model evaluation.

    Uses the version from the metadata to resolve the correct storage path.

    Args:
        context: Dagster op execution context.
        metadata: Dataset metadata containing configuration and file info.

    Returns:
        List of EMAT sensor data files.

    Raises:
        FileNotFoundError: If dataset files cannot be found in storage.
    """
    context.log.info(f"Config for {metadata.name} v{metadata.version} dataset {metadata.sub_dir}")

    files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=metadata.versioned_data_path(Dirnames.iq_cleaned),
        filter_str=metadata.config["filter_str"],
        file_extension=metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(files)} {metadata.sub_dir} files for backbone model "
        f"processing in dataset '{metadata.name}' v{metadata.version}"
    )
    return files


@op(
    required_resource_keys={"dataset_storage"},
    out={
        "train_metadata": Out(dagster_type=DatasetMetadata),
        "test_metadata": Out(dagster_type=DatasetMetadata),
        "val_metadata": Out(dagster_type=DatasetMetadata),
    },
)
def load_dataset_metadata_op(
    context: OpExecutionContext,
    config: LoadDatasetConfig,
):
    """Load metadata for train, test, and validation datasets for backbone model training.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Configuration specifying dataset name and version.

    Yields:
        train_metadata: Training dataset metadata
        test_metadata: Test dataset metadata
        val_metadata: Validation dataset metadata

    Raises:
        FileNotFoundError: If metadata files cannot be found in storage.
    """
    context.log.info(f"Loading dataset metadata for '{config.name}' v{config.version}")

    metadata_train = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=config.name,
        version=config.version,
        sub_dir=Dirnames.train_dataset,
    )
    metadata_test = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=config.name,
        version=config.version,
        sub_dir=Dirnames.test_dataset,
    )
    metadata_val = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=config.name,
        version=config.version,
        sub_dir=Dirnames.validation_dataset,
    )

    context.log.info(
        f"Loaded metadata for train ({Dirnames.train_dataset}), "
        f"test ({Dirnames.test_dataset}), and validation ({Dirnames.validation_dataset}) "
        f"datasets v{config.version}"
    )

    yield Output(metadata_train, output_name="train_metadata")
    yield Output(metadata_test, output_name="test_metadata")
    yield Output(metadata_val, output_name="val_metadata")


@op(
    required_resource_keys={"dataset_storage"},
)
def read_mpfloop_reference_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> pl.DataFrame | None:
    """Read MPF loop reference data from a pre-stored CSV in the dataset.

    If no reference data is found, None will be returned.

    Args:
        context: Dagster op execution context providing resources and logging.
        metadata: Metadata of dataset from which the reference data is read.

    Returns:
        DataFrame with MPF loop reference data, or None if not found.
    """

    base_path = context.resources.dataset_storage.base_path
    path = Path(
        *[
            base_path,
            metadata.versioned_data_path(),
            Dirnames.laboratory_reference,
            Filenames.mpf_loop_references,
        ]
    )

    try:
        mpfloop_reference = pl.read_csv(path, encoding=MPFLOOP_REFERENCE_ENCODING)
        mpfloop_reference = mpfloop_reference.with_columns(
            pl.col("Time").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S").alias("Time")
        )

    except Exception as e:
        mpfloop_reference = None
        context.log.warning(
            f"No MPF loop reference data found in dataset {metadata.name}; the following "
            f"exception: '{e}' was returned. Returning 'None'."
        )

    return mpfloop_reference


@op(
    required_resource_keys={"dataset_storage"},
)
def read_camera_reference_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> pl.DataFrame | None:
    """Read camera reference data from a pre-stored CSV in the dataset.

    If no reference data is found, None will be returned.

    Args:
        context: Dagster op execution context providing resources and logging.
        metadata: Metadata of dataset from which the camera reference data is read.

    Returns:
        DataFrame with camera reference data, or None if not found.
    """

    base_path = context.resources.dataset_storage.base_path
    path = Path(
        *[
            base_path,
            metadata.versioned_data_path(),
            Dirnames.laboratory_reference,
            Filenames.camera_references,
        ]
    )

    try:
        camera_reference = pl.read_csv(path)
        camera_reference = camera_reference.with_columns(
            pl.col("Time").str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S").alias("Time")
        )

    except Exception as e:
        camera_reference = None
        context.log.warning(
            f"No camera reference data found in dataset {metadata.name}; the following "
            f"exception: '{e}' was returned. Returning 'None'."
        )

    return camera_reference
