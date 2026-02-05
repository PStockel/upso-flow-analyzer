"""Ops to load dataset metadata and files for backbone model training and evaluation."""

from pathlib import Path

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_all_sensor_files
from flowanalyzer.datasets.configs import LoadDatasetConfig
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata, load_dataset_metadata
from flowanalyzer.utils.filenames import Dirnames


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


@op(required_resource_keys={"dataset_storage"})
def get_train_files_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Collect and load training EMAT dataset files for backbone model training.

    Args:
        context: Dagster op execution context providing resources and logging.
        metadata: Dataset metadata containing configuration and file info.

    Returns:
        List of EMAT sensor data files for training.

    Raises:
        FileNotFoundError: If dataset files cannot be found in storage.
    """
    context.log.info(f"Config for train dataset: {metadata.config}")

    train_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[metadata.name, metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=metadata.config["filter_str"],
        file_extension=metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(train_files)} training files for training the backbone model"
    )
    return train_files


@op(required_resource_keys={"dataset_storage"})
def get_validation_files_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Collect and load validation EMAT dataset files for backbone model training.

    Args:
        context: Dagster op execution context providing resources and logging.
        metadata: Dataset metadata containing configuration and file info.

    Returns:
        List of EMAT sensor data files for validation.

    Raises:
        FileNotFoundError: If dataset files cannot be found in storage.
    """
    context.log.info(f"Config for validation dataset: {metadata.config}")

    val_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[metadata.name, metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=metadata.config["filter_str"],
        file_extension=metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(val_files)} validation files for training the backbone model"
    )
    return val_files


@op(required_resource_keys={"dataset_storage"})
def get_test_files_op(
    context: OpExecutionContext,
    metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Collect and load test EMAT dataset files for backbone model evaluation.

    Args:
        context: Dagster op execution context providing resources and logging.
        metadata: Dataset metadata containing configuration and file info.

    Returns:
        List of EMAT sensor data files for testing.

    Raises:
        FileNotFoundError: If dataset files cannot be found in storage.
    """
    context.log.info(f"Config for test dataset: {metadata.config}")

    test_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[metadata.name, metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=metadata.config["filter_str"],
        file_extension=metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(f"Registered {len(test_files)} test files for training the backbone model")
    return test_files
