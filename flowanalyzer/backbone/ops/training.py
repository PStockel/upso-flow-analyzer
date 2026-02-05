"""Ops for backbone model training pipeline."""

from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.backbone.configs import EvaluateModelConfig, TrainModelConfig
from flowanalyzer.backbone.ops.bscandataset import embed_bscan_dataset
from flowanalyzer.backbone.ops.evaluation import evaluate_embeddings
from flowanalyzer.data.flow.reference import load_cleaned_reference_from_file
from flowanalyzer.data.sensor.bscan import BscanDataset, BscanSampler
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_all_sensor_files
from flowanalyzer.datasets.configs import DatasetPipelineConfig, LoadDatasetConfig
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata, load_dataset_metadata
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.registry import add_description_to_run
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.ioutils import get_max_batch_size
from flowanalyzer.versioning.utils import save_config_to_run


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


@op(required_resource_keys={"mlflow_resource"})
def train_backbone_model_op(
    context: OpExecutionContext,
    train_files: list[EmatSensorDataFile],
    train_metadata: DatasetMetadata,
    val_files: list[EmatSensorDataFile],
    val_metadata: DatasetMetadata,
    config: TrainModelConfig,
) -> BaseAutoEncoder:
    """Train the backbone model for fingerprint calculation.

    Args:
        context: Dagster op execution context providing resources and logging.
        train_files: List of training data files.
        train_metadata: Training dataset metadata.
        val_files: List of validation data files.
        val_metadata: Validation dataset metadata.
        config: Training configuration with model params and hyperparameters.

    Returns:
        Trained BaseAutoEncoder model.

    Raises:
        ValueError: If files lists are empty or configurations are invalid.
    """
    if not train_files:
        raise ValueError("Cannot train model: train_files list is empty")
    if not val_files:
        raise ValueError("Cannot train model: val_files list is empty")

    measurements_to_load = train_metadata.config["measurements_to_load"]

    context.log.info(
        f"Initializing {config.model_name} model with parameters: {config.model_params}"
    )

    autoencoder: BaseAutoEncoder = get_model_from_class(
        model_name=config.model_name,
        **config.model_params,
    )

    bscan_memory = (
        int(np.prod(autoencoder.input_size)) * autoencoder.input_channels * 4
    )  # 4 bytes for float32

    batch_size = min(
        config.batch_size,
        get_max_batch_size(
            bscan_memory=bscan_memory,
            device_type=autoencoder.encoder.device.type,
        ),
    )
    if batch_size < config.batch_size:
        context.log.warning(
            f"Reducing batch size from {config.batch_size} to {batch_size} due to memory "
            f"constraints."
        )

    context.log.info("Creating training dataset and dataloader")
    train_dataset = BscanDataset(
        dataset_metadata=train_metadata,
        files=train_files,
        measurements_to_load=measurements_to_load,
        shuffle=True,
    )
    train_sampler = BscanSampler(dataset=train_dataset, fraction=config.train_sampling)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        collate_fn=autoencoder.collate_bscans,
    )

    context.log.info("Creating validation dataset and dataloader")
    val_dataset = BscanDataset(
        dataset_metadata=val_metadata,
        files=val_files,
        measurements_to_load=measurements_to_load,
        shuffle=False,
    )
    val_sampler = BscanSampler(val_dataset, config.val_sampling)
    val_dataloader = DataLoader(
        dataset=val_dataset,
        sampler=val_sampler,
        batch_size=batch_size,
        collate_fn=autoencoder.collate_bscans,
    )

    context.log.info(
        f"Starting training for {config.epochs} epochs with batch size {batch_size} "
        f"and learning rate {config.learning_rate}"
    )
    autoencoder.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        epochs=config.epochs,
        batch_size=batch_size,
        learning_rate=config.learning_rate,
        logger=context.log,
    )

    context.log.info("Training finished successfully")
    return autoencoder


@op(required_resource_keys={"dataset_storage"})
def evaluate_backbone_model_op(
    context: OpExecutionContext,
    test_files: list[EmatSensorDataFile],
    test_metadata: DatasetMetadata,
    trained_model: BaseAutoEncoder,
    config: EvaluateModelConfig,
) -> BaseAutoEncoder:
    """Evaluate the trained backbone model on test dataset.

    Args:
        context: Dagster op execution context providing resources and logging.
        test_files: List of test data files.
        test_metadata: Test dataset metadata.
        trained_model: Trained autoencoder model to evaluate.
        config: Evaluation configuration.

    Returns:
        The evaluated (same) model after logging metrics.

    Raises:
        ValueError: If test_files list is empty.
    """
    if not test_files:
        raise ValueError("Cannot evaluate model: test_files list is empty")

    measurements_to_load = test_metadata.config["measurements_to_load"]

    context.log.info("Creating test dataset and dataloader")
    test_dataset = BscanDataset(
        dataset_metadata=test_metadata,
        measurements_to_load=measurements_to_load,
        files=test_files,
        shuffle=False,
    )
    test_sampler = BscanSampler(test_dataset, config.test_sampling)
    test_dataloader = DataLoader(
        dataset=test_dataset,
        sampler=test_sampler,
        batch_size=32,
        collate_fn=trained_model.collate_bscans,
    )

    context.log.info("Computing test loss metrics")
    loss_dict_test = trained_model._calculate_loss_dict(dataloader=test_dataloader)
    trained_model.log_metric_to_mlflow(
        metric_dict=loss_dict_test,
        evaluation_type="Testing",
        logger=context.log,
    )

    context.log.info("Generating embeddings from test dataset")
    embeddings = embed_bscan_dataset(
        dataloader=test_dataloader,
        model=trained_model,
        logger=context.log,
    )

    sub_directory = Path(*[test_metadata.name, Dirnames.test_dataset, Dirnames.cleaned_reference])

    context.log.info(f"Loading reference data from {sub_directory}")
    try:
        reference_data = load_cleaned_reference_from_file(
            data_storage=context.resources.dataset_storage,
            sub_directory=sub_directory,
            file_pattern="",
            file_extension=".csv",
            time_of_first_measurement=embeddings[0].timestamp,
            time_of_last_measurement=embeddings[-1].timestamp,
            logger=context.log,
        )
    except FileNotFoundError as error:
        context.log.warning(
            f"Reference data could not be loaded for time domain {embeddings[0].timestamp} "
            f"to {embeddings[-1].timestamp}. Evaluation is skipped: {error}"
        )
        return trained_model

    context.log.info("Evaluating embeddings against reference data")
    evaluate_embeddings(embeddings=embeddings, reference_data=reference_data, logger=context.log)

    context.log.info("Model evaluation completed successfully")
    return trained_model


@op(required_resource_keys={"mlflow_resource"})
def log_backbone_model_op(
    context: OpExecutionContext,
    evaluated_model: BaseAutoEncoder,
    train_metadata: DatasetMetadata,
) -> str:
    """Log the trained and evaluated backbone model to MLflow.

    Args:
        context: Dagster op execution context providing resources and logging.
        evaluated_model: Trained and evaluated autoencoder model.
        train_metadata: Training dataset metadata for config logging.

    Returns:
        MLflow run ID where the model was logged.

    Raises:
        RuntimeError: If MLflow logging fails.
    """
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id

    context.log.info(f"Logging model to MLflow run: {mlflow_run_id}")

    # Save dataset config to mlflow (only train as train, validation and test share config)
    dataset_config = DatasetPipelineConfig(**train_metadata.config)
    save_config_to_run(
        dataset_config.get_sampling_config(),
        run_id=mlflow_run_id,
        subdir="",
        logger=context.log,
    )
    save_config_to_run(
        dataset_config.get_cleaning_config(),
        run_id=mlflow_run_id,
        subdir="",
        logger=context.log,
    )

    run_config = get_run_config(context)
    log_abstract_model(
        model=evaluated_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=evaluated_model,
        job_config=run_config,
        logger=context.log,
    )
    add_description_to_run(
        jobname=context.job_name,
        dagster_run_id=context.dagster_run.run_id,
        mlflow_run_id=mlflow_run_id,
        model=evaluated_model,
        run_config=run_config,
    )

    log_dagster_run_config(config=run_config)

    context.log.info("Model logged to MLflow successfully")
    return mlflow_run_id
