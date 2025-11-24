"""Assets for fingerprint backbone training of EMAT sensor data."""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset
from torch.utils.data import DataLoader

from flowanalyzer.backbone.configs import (
    EvaluateModelConfig,
    TrainModelConfig,
)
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


@multi_asset(
    required_resource_keys={"dataset_storage"},
    group_name="dataset",
    outs={
        "backbone_train_metadata": AssetOut(),
        "backbone_test_metadata": AssetOut(),
        "backbone_val_metadata": AssetOut(),
    },
)
def backbone_get_datasets_metadata(context: AssetExecutionContext, config: LoadDatasetConfig):
    """Asset to load metadata for train, test and val datasets for backbone model training."""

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
    yield Output(metadata_train, output_name="backbone_train_metadata")
    yield Output(metadata_test, output_name="backbone_test_metadata")
    yield Output(metadata_val, output_name="backbone_val_metadata")


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="dataset",
)
def backbone_train_files(
    context: AssetExecutionContext,
    backbone_train_metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Asset to collect and load training EMAT dataset files of the backbone model."""

    context.log.info(f"Config for train dataset: {backbone_train_metadata.config}")
    train_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(
            *[backbone_train_metadata.name, backbone_train_metadata.sub_dir, Dirnames.iq_cleaned]
        ),
        filter_str=backbone_train_metadata.config["filter_str"],
        file_extension=backbone_train_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(train_files)} training files for training the backbone model",
    )
    return train_files


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="dataset",
)
def backbone_val_files(
    context: AssetExecutionContext,
    backbone_val_metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Asset to collect and load validation EMAT dataset files of the backbone model."""

    context.log.info(f"Config for val dataset: {backbone_val_metadata.config}")
    val_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(
            *[backbone_val_metadata.name, backbone_val_metadata.sub_dir, Dirnames.iq_cleaned]
        ),
        filter_str=backbone_val_metadata.config["filter_str"],
        file_extension=backbone_val_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(val_files)} validation files for training the backbone model",
    )
    return val_files


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="dataset",
)
def backbone_test_files(
    context: AssetExecutionContext,
    backbone_test_metadata: DatasetMetadata,
) -> list[EmatSensorDataFile]:
    """Asset to collect and load test EMAT dataset files of the backbone model."""

    context.log.info(f"Config for val dataset: {backbone_test_metadata.config}")
    test_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(
            *[backbone_test_metadata.name, backbone_test_metadata.sub_dir, Dirnames.iq_cleaned]
        ),
        filter_str=backbone_test_metadata.config["filter_str"],
        file_extension=backbone_test_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(f"Registered {len(test_files)} test files for training the backbone model")
    return test_files


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="backbone_training",
)
def backbone_trained_model(  # noqa: PLR0913
    context: AssetExecutionContext,
    backbone_train_files: list[EmatSensorDataFile],
    backbone_train_metadata: DatasetMetadata,
    backbone_val_files: list[EmatSensorDataFile],
    backbone_val_metadata: DatasetMetadata,
    config: TrainModelConfig,
):
    """Asset to train the backbone model for the fingerprint calculation"""
    measurements_to_load = backbone_train_metadata.config["measurements_to_load"]

    # TODO: check if fingerprint or autocalibration model_class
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
            f"constraints.",
        )

    train_dataset = BscanDataset(
        dataset_metadata=backbone_train_metadata,
        files=backbone_train_files,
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

    val_dataset = BscanDataset(
        dataset_metadata=backbone_val_metadata,
        files=backbone_val_files,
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

    autoencoder.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        epochs=config.epochs,
        batch_size=batch_size,
        learning_rate=config.learning_rate,
        logger=context.log,
    )

    context.log.info("Training finished")

    return autoencoder


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="backbone_training",
)
def backbone_evaluated_model(
    context: AssetExecutionContext,
    backbone_test_files: list[EmatSensorDataFile],
    backbone_test_metadata: DatasetMetadata,
    backbone_trained_model: BaseAutoEncoder,
    config: EvaluateModelConfig,
):
    """Asset to evaluate the backbone model for the fingerprint calculation"""

    measurements_to_load = backbone_test_metadata.config["measurements_to_load"]

    test_dataset = BscanDataset(
        dataset_metadata=backbone_test_metadata,
        measurements_to_load=measurements_to_load,
        files=backbone_test_files,
        shuffle=False,
    )
    test_sampler = BscanSampler(test_dataset, config.test_sampling)
    test_dataloader = DataLoader(
        dataset=test_dataset,
        sampler=test_sampler,
        batch_size=32,
        collate_fn=backbone_trained_model.collate_bscans,
    )

    loss_dict_test = backbone_trained_model._calculate_loss_dict(dataloader=test_dataloader)
    backbone_trained_model.log_metric_to_mlflow(
        metric_dict=loss_dict_test,
        evaluation_type="Testing",
        logger=context.log,
    )

    embeddings = embed_bscan_dataset(
        dataloader=test_dataloader,
        model=backbone_trained_model,
        logger=context.log,
    )

    sub_directory = Path(
        *[backbone_test_metadata.name, Dirnames.test_dataset, Dirnames.cleaned_reference],
    )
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
    except FileNotFoundError:
        context.log.warning(
            f"Reference data could not be loaded for time domain {embeddings[0].timestamp} "
            f"to {embeddings[-1].timestamp}. Evaluation is skipped.",
        )
        return backbone_trained_model

    evaluate_embeddings(embeddings=embeddings, reference_data=reference_data, logger=context.log)

    return backbone_trained_model


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="fingerprint_model",
)
def backbone_logged_model(
    context: AssetExecutionContext,
    backbone_evaluated_model: BaseAutoEncoder,
    backbone_train_metadata: DatasetMetadata,
):
    """Asset to log the trained backbone model for the fingerprint calculation"""

    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id

    # save dataset config to mlflow. Only for train as train, validation and test are the same
    dataset_config = DatasetPipelineConfig(**backbone_train_metadata.config)
    save_config_to_run(
        dataset_config.get_sampling_config(),
        run_id=mlflow_run_id,
        subdir="",
        logger=context.log,
    )
    save_config_to_run(
        dataset_config.get_cleaning_config(), run_id=mlflow_run_id, subdir="", logger=context.log
    )
    run_config = get_run_config(context)
    log_abstract_model(
        model=backbone_evaluated_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=backbone_evaluated_model,
        job_config=run_config,
        logger=context.log,
    )
    add_description_to_run(
        jobname=context.job_name,
        dagster_run_id=context.dagster_run.run_id,
        mlflow_run_id=mlflow_run_id,
        model=backbone_evaluated_model,
        run_config=run_config,
    )

    log_dagster_run_config(config=run_config)
