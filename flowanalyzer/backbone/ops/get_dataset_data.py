"""Ops to load dataset metadata and files for backbone model training and evaluation."""

from pathlib import Path

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_all_sensor_files
from flowanalyzer.datasets.configs import LoadDatasetConfig
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata, load_dataset_metadata
from flowanalyzer.utils.filenames import Dirnames


@op(required_resource_keys={"dataset_storage"})
def get_dataset_files_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """
    Collect and load test EMAT dataset files for backbone model evaluation for a given dataset
    metadata.

    Args:
        context: Dagster op execution context.
        metadata: Dataset metadata containing configuration and file info.

    Returns:
        List of EMAT sensor data files.

    Raises:
        FileNotFoundError: If dataset files cannot be found in storage.
    """
    context.log.info(f"Config for {metadata.name} dataset {metadata.sub_dir}")

    files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[metadata.name, metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=metadata.config["filter_str"],
        file_extension=metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(files)} {metadata.sub_dir} files for backbone model "
        f"processing in dataset '{metadata.name}'"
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
def load_datasets_metadata_op(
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
    context.log.info(f"Loading dataset metadata for '{config.name}'")

    metadata_train = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=config.name,
        sub_dir=Dirnames.train_dataset,
    )
    metadata_test = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=config.name,
        sub_dir=Dirnames.test_dataset,
    )
    metadata_val = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage,
        name=config.name,
        sub_dir=Dirnames.validation_dataset,
    )

    context.log.info(
        f"Loaded metadata for train ({Dirnames.train_dataset}), "
        f"test ({Dirnames.test_dataset}), and validation ({Dirnames.validation_dataset}) datasets"
    )

    yield Output(metadata_train, output_name="train_metadata")
    yield Output(metadata_test, output_name="test_metadata")
    yield Output(metadata_val, output_name="val_metadata")
