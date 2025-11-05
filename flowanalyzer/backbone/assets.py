"""Assets for fingerprint backbone training of EMAT sensor data."""

from pathlib import Path

import numpy as np
from dagster import AssetExecutionContext, asset
from torch.utils.data import DataLoader

from flowanalyzer.backbone.configs import (
    DatasetPipelineConfig,
    EvaluateModelConfig,
    LoadDatasetConfig,
    PretrainedResNetConfig,
    TrainModelConfig,
)
from flowanalyzer.backbone.ops.bscandataset import (
    BscanDataset,
    BscanSampler,
    compose_bscans_to_tensor,
    embed_bscan_dataset,
)
from flowanalyzer.backbone.ops.evaluation import evaluate_embeddings
from flowanalyzer.data.flow.reference import (
    load_cleaned_reference_from_file,
)
from flowanalyzer.data.sensor.file import (
    EmatSensorDataFile,
    collect_all_sensor_files,
)
from flowanalyzer.datasets.ops.datasetmetadata import DatasetMetadata, load_dataset_metadata
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.fingerprint.resnetencoder import ResNetAutoEncoder
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.ioutils import get_max_batch_size


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def backbone_datasets_metadata(context: AssetExecutionContext, config: LoadDatasetConfig):
    """Asset to load metadata for train, test and val datasets for backbone model training."""

    metadata = {
        "train": load_dataset_metadata(
            dataset_storage=context.resources.dataset_storage,
            name=config.name,
            sub_dir="train",
        ),
        "test": load_dataset_metadata(
            dataset_storage=context.resources.dataset_storage,
            name=config.name,
            sub_dir="test",
        ),
        "val": load_dataset_metadata(
            dataset_storage=context.resources.dataset_storage,
            name=config.name,
            sub_dir="val",
        ),
    }
    return metadata


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def backbone_train_files(
    context: AssetExecutionContext,
    backbone_datasets_metadata: dict[str, DatasetMetadata],
):
    """Asset to collect and load training EMAT dataset files of the backbone model."""

    train_metadata = backbone_datasets_metadata["train"]
    context.log.info(f"Config for train dataset: {train_metadata.config}")
    train_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[train_metadata.name, train_metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=train_metadata.config["filter_str"],
        file_extension=train_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(train_files)} training files for training the backbone model",
    )
    return train_files


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def backbone_val_files(
    context: AssetExecutionContext,
    backbone_datasets_metadata: dict[str, DatasetMetadata],
):
    """Asset to collect and load validation EMAT dataset files of the backbone model."""

    val_metadata = backbone_datasets_metadata["val"]
    context.log.info(f"Config for val dataset: {val_metadata.config}")
    val_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[val_metadata.name, val_metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=val_metadata.config["filter_str"],
        file_extension=val_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(val_files)} validation files for training the backbone model",
    )
    return val_files


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def backbone_test_files(
    context: AssetExecutionContext,
    backbone_datasets_metadata: dict[str, DatasetMetadata],
):
    """Asset to collect and load test EMAT dataset files of the backbone model."""

    test_metadata = backbone_datasets_metadata["test"]
    context.log.info(f"Config for val dataset: {test_metadata.config}")
    test_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[test_metadata.name, test_metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=test_metadata.config["filter_str"],
        file_extension=test_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(f"Registered {len(test_files)} test files for training the backbone model")
    return test_files


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="backbone_training",
)
def trained_backbone_model(
    context: AssetExecutionContext,
    backbone_train_files: list[EmatSensorDataFile],
    backbone_val_files: list[EmatSensorDataFile],
    backbone_datasets_metadata: dict[str, DatasetMetadata],
    config: TrainModelConfig,
):
    """Asset to train the backbone model for the fingerprint calculation"""

    measurements_to_load = backbone_datasets_metadata["train"].config["measurements_to_load"]

    # TODO: check if fingerprint or autocalibration model_class
    autoencoder: BaseAutoEncoder = get_model_from_class(
        model_name=config.model_name,
        model_class=config.model_class,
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
        dataset_metadata=backbone_datasets_metadata["train"],
        files=backbone_train_files,
        measurements_to_load=measurements_to_load,
        shuffle=True,
    )
    train_sampler = BscanSampler(train_dataset, config.train_sampling)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        collate_fn=autoencoder.compose_bscans_to_tensor,
    )

    val_dataset = BscanDataset(
        dataset_metadata=backbone_datasets_metadata["val"],
        files=backbone_val_files,
        measurements_to_load=measurements_to_load,
        shuffle=False,
    )
    val_sampler = BscanSampler(val_dataset, config.val_sampling)
    val_dataloader = DataLoader(
        dataset=val_dataset,
        sampler=val_sampler,
        batch_size=batch_size,
        collate_fn=autoencoder.compose_bscans_to_tensor,
    )

    autoencoder.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        epochs=config.epochs,
        batch_size=batch_size,
        learning_rate=config.learning_rate,
        tags=get_tags(context),
        logger=context.log,
    )

    context.log.info("Training finished")

    return autoencoder


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="backbone_training",
)
def evaluated_backbone_model(
    context: AssetExecutionContext,
    backbone_test_files: list[EmatSensorDataFile],
    backbone_datasets_metadata: dict[str, DatasetMetadata],
    trained_backbone_model: BaseAutoEncoder,
    config: EvaluateModelConfig,
):
    """Asset to evaluate the backbone model for the fingerprint calculation"""

    measurements_to_load = backbone_datasets_metadata["train"].config["measurements_to_load"]

    test_dataset = BscanDataset(
        dataset_metadata=backbone_datasets_metadata["test"],
        measurements_to_load=measurements_to_load,
        files=backbone_test_files,
        shuffle=False,
    )
    test_sampler = BscanSampler(test_dataset, config.test_sampling)
    test_dataloader = DataLoader(
        dataset=test_dataset,
        sampler=test_sampler,
        batch_size=1,
        collate_fn=compose_bscans_to_tensor,
    )

    trained_backbone_model.evaluate(test_dataloader=test_dataloader)

    embeddings = embed_bscan_dataset(
        dataloader=test_dataloader,
        model=trained_backbone_model,
        logger=context.log,
    )

    sub_directory = Path(
        *[backbone_datasets_metadata["test"].name, "test", Dirnames.cleaned_reference],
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
            f"to {embeddings[-1].timestamp}. Evaluation is skipped."
        )
        return trained_backbone_model

    evaluate_embeddings(embeddings=embeddings, reference_data=reference_data, logger=context.log)

    return trained_backbone_model


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="resnet_backbone",
)
def pretrained_resnet(
    context: AssetExecutionContext,
    config: PretrainedResNetConfig,
):
    """Asset to load the pretrained ResNet model for the fingerprint calculation"""

    encoder = ResNetAutoEncoder(
        name=config.model_name,
    )

    encoder.log_model(
        input_tensor=None,
        artifact_path=config.model_name,
    )

    return encoder


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="resnet_backbone",
)
def logged_pretrained_resnet(
    context: AssetExecutionContext,
    pretrained_resnet: ResNetAutoEncoder,
):
    """Asset to load the pretrained ResNet model for the fingerprint calculation"""

    context.log.info("Logging pretrained ResNet model to MLflow")
    run_id = context.resources.mlflow_resource.mlflow_run_id
    log_abstract_model(
        model=pretrained_resnet,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="backbone_training",
)
def logged_backbone_model(
    context: AssetExecutionContext,
    backbone_datasets_metadata: dict[str, DatasetMetadata],
    evaluated_backbone_model: BaseAutoEncoder,
):
    """Asset to log the trained backbone model for the fingerprint calculation"""

    dataset_config = DatasetPipelineConfig(**backbone_datasets_metadata["train"].config)
    evaluated_backbone_model.sampling = dataset_config.get_sampling_config().model_dump()
    evaluated_backbone_model.cleaning = dataset_config.get_cleaning_config().model_dump()

    run_id = context.resources.mlflow_resource.mlflow_run_id
    log_abstract_model(
        model=evaluated_backbone_model,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)
