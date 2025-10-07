"""Assets for fingerprint generation of EMAT sensor data."""

from pathlib import Path

import pandas as pd
from dagster import AssetExecutionContext, asset
from torch.utils.data import DataLoader

from flowanalyzer.backbone.configs import (
    DatasetPipelineConfig,
    LoadDatasetConfig,
    LoadEmatSensorFilesConfig,
    PreprocessingConfig,
    PretrainedResNetConfig,
    TrainModelConfig,
)
from flowanalyzer.backbone.ops.dataset import (
    BscanDataset,
    DatasetMetadata,
    collate_bscans,
    collate_channeled_bscans,
    get_dataset_config,
    get_sampling_factor,
    load_dataset_metadata,
    load_or_create_dataset_metadata,
)
from flowanalyzer.data.sensor.bscan import (
    load_bscans_from_file_list,
    save_bscans_to_hdf5,
)
from flowanalyzer.data.sensor.file import (
    EmatSensorDataFile,
    collect_all_sensor_files,
    collect_sensor_files,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.configs import (
    NormalizationParametersConfig,
)
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.fingerprint.resnetencoder import ResNetAutoEncoder
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Dirnames


@asset(
    required_resource_keys={"input_storage"},
    group_name="dataset_generation",
)
def registered_raw_sensor_files(
    context: AssetExecutionContext, config: LoadEmatSensorFilesConfig
) -> list[EmatSensorDataFile]:
    """Asset to collect and load EMAT sensor files that should be used to for training dataset."""

    input_storage: DataStorage = context.resources.input_storage

    context.log.info(f"Loading EMAT sensor data from {input_storage.base_path} ")
    emat_sensor_files = collect_sensor_files(
        data_storage=input_storage,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=context.log,
    )

    context.log.info(f"Registered {len(emat_sensor_files)} files in {input_storage.base_path} ")
    return emat_sensor_files


@asset(
    required_resource_keys={"dataset_pipeline_config"},
    group_name="dataset_generation",
)
def dataset_normalization_parameters(
    context: AssetExecutionContext,
    registered_raw_sensor_files: list[EmatSensorDataFile],
    config: NormalizationParametersConfig,
):
    """Asset to sample EMAT sensor data."""

    cleaning_config = context.resources.dataset_pipeline_config.get_cleaning_config()
    sampling_config = context.resources.dataset_pipeline_config.get_sampling_config()
    measurements_config = context.resources.dataset_pipeline_config.get_load_measurements_config()

    sampling_factor = get_sampling_factor(sensor_files=registered_raw_sensor_files)

    bscans_loaded = load_bscans_from_file_list(
        sensor_files=registered_raw_sensor_files,
        measurements_to_load=measurements_config.measurements_to_load,
        sampling_factor=sampling_factor,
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
def preprocessed_dataset(
    context: AssetExecutionContext,
    registered_raw_sensor_files: list[EmatSensorDataFile],
    dataset_normalization_parameters: NormalizationParameters,
    config: PreprocessingConfig,
):
    """Asset to sample EMAT sensor data."""

    if config.sub_folder not in ["train", "test", "val"]:
        raise ValueError("sub_folder must be one of 'train', 'test', or 'val'")

    dataset_name = context.resources.dataset_pipeline_config.get_dataset_name()

    cleaning_config = context.resources.dataset_pipeline_config.get_cleaning_config()
    sampling_config = context.resources.dataset_pipeline_config.get_sampling_config()
    measurements_config = context.resources.dataset_pipeline_config.get_load_measurements_config()

    dataset_config = get_dataset_config(
        sensor_files=registered_raw_sensor_files,
        dataset_config=context.resources.dataset_pipeline_config,
    )

    metadata = load_or_create_dataset_metadata(
        context.resources.dataset_storage,
        name=dataset_name,
        sub_dir=config.sub_folder,
        config=dataset_config,
        logger=context.log,
    )

    logged_bscans = pd.DataFrame()

    batch_list = [
        registered_raw_sensor_files[i : i + config.batch_size]
        for i in range(0, len(registered_raw_sensor_files), config.batch_size)
    ]
    for batch_index, sensor_files in enumerate(batch_list):
        context.log.info(f"Processing batch {batch_index + 1} of {len(batch_list)}")
        bscans_loaded = load_bscans_from_file_list(
            sensor_files=sensor_files,
            measurements_to_load=measurements_config.measurements_to_load,
            sampling_factor=1,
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

        bscans_normalized = normalize_emat_sensor_data(
            bscans=bscans_sampled,
            normalization_parameters=dataset_normalization_parameters,
            logger=context.log,
        )

        save_bscans_to_hdf5(
            data_storage=context.resources.dataset_storage,
            logger=context.log,
            bscans=bscans_normalized,
            subdir=Path(*[dataset_name, config.sub_folder]),
        )

        logged_bscans = pd.concat(
            [logged_bscans, pd.DataFrame([bscan.to_dict() for bscan in bscans_normalized])],
            ignore_index=True,
        )

    metadata.update(
        logged_bscans=logged_bscans,
        run_id=context.run_id,
    )

    metadata.log_dataset(dataset_storage=context.resources.dataset_storage)


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def dataset_metadata(context: AssetExecutionContext, config: LoadDatasetConfig):
    """Asset to load metadata for train, test and val folder for the given dataset name."""

    metadata = {}
    metadata["train"] = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage, name=config.name, sub_dir="train"
    )
    metadata["test"] = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage, name=config.name, sub_dir="test"
    )
    metadata["val"] = load_dataset_metadata(
        dataset_storage=context.resources.dataset_storage, name=config.name, sub_dir="val"
    )
    return metadata


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def train_files(
    context: AssetExecutionContext,
    dataset_metadata: dict[str, DatasetMetadata],
):
    """Asset to collect and load EMAT sensor files for training of backbone model."""

    train_metadata = dataset_metadata["train"]
    context.log.info(f"Config for train dataset: {train_metadata.config}")
    train_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[train_metadata.name, train_metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=train_metadata.config["filter_str"],
        file_extension=train_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(train_files)} training files for training the backbone model"
    )
    return train_files


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def val_files(
    context: AssetExecutionContext,
    dataset_metadata: dict[str, DatasetMetadata],
):
    """Asset to collect and load EMAT sensor files for validation of backbone model."""

    val_metadata = dataset_metadata["val"]
    context.log.info(f"Config for val dataset: {val_metadata.config}")
    val_files = collect_all_sensor_files(
        data_storage=context.resources.dataset_storage,
        sub_directory=Path(*[val_metadata.name, val_metadata.sub_dir, Dirnames.iq_cleaned]),
        filter_str=val_metadata.config["filter_str"],
        file_extension=val_metadata.config["file_extension"],
        logger=context.log,
    )

    context.log.info(
        f"Registered {len(val_files)} validation files for training the backbone model"
    )
    return val_files


@asset(
    required_resource_keys={"dataset_storage"},
    group_name="backbone_training",
)
def test_files(
    context: AssetExecutionContext,
    dataset_metadata: dict[str, DatasetMetadata],
):
    """Asset to collect and load EMAT sensor files for testing of backbone model."""

    test_metadata = dataset_metadata["test"]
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
    train_files: list[EmatSensorDataFile],
    val_files: list[EmatSensorDataFile],
    dataset_metadata: dict[str, DatasetMetadata],
    config: TrainModelConfig,
):
    """Asset to train the backbone model for the fingerprint calculation"""

    measurements_to_load = dataset_metadata["train"].config["measurements_to_load"]

    # TODO: check if fingerprint or autocalibration model_class
    encoder = get_model_from_class(
        model_name=config.model_name,
        model_class=config.model_class,
        **config.model_params,
    )

    train_dataloader = DataLoader(
        BscanDataset(
            dataset_metadata=dataset_metadata["train"],
            files=train_files,
            measurements_to_load=measurements_to_load,
            shuffle=True,
            sampling_factor=config.sampling_factor,
        ),
        batch_size=config.batch_size,
        collate_fn=collate_channeled_bscans if encoder.combines_channels else collate_bscans,
    )
    val_dataloader = DataLoader(
        BscanDataset(
            dataset_metadata=dataset_metadata["val"],
            files=val_files,
            measurements_to_load=measurements_to_load,
            shuffle=False,
            sampling_factor=config.sampling_factor,
        ),
        batch_size=config.batch_size,
        collate_fn=collate_channeled_bscans if encoder.combines_channels else collate_bscans,
    )

    encoder.train(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        epochs=config.epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        tags=get_tags(context),
        logger=context.log,
    )

    context.log.info("Training finished")

    return encoder


@asset(
    required_resource_keys={"dataset_storage", "mlflow_resource"},
    group_name="backbone_training",
)
def evaluated_backbone_model(
    context: AssetExecutionContext,
    test_files: list[EmatSensorDataFile],
    dataset_metadata: dict[str, DatasetMetadata],
    trained_backbone_model: BaseAutoEncoder,
):
    """Asset to train the backbone model for the fingerprint calculation"""

    measurements_to_load = dataset_metadata["train"].config["measurements_to_load"]

    test_dataloader = DataLoader(
        BscanDataset(
            dataset_metadata=dataset_metadata["test"],
            measurements_to_load=measurements_to_load,
            files=test_files,
            shuffle=False,
        ),
        batch_size=1,
        collate_fn=(
            collate_channeled_bscans if trained_backbone_model.combines_channels else collate_bscans
        ),
    )

    trained_backbone_model.evaluate(test_dataloader=test_dataloader)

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
    pretrained_resnet.log_abstract_model(
        run_id=run_id,
        params=pretrained_resnet.to_params_dict(),
        tags=get_tags(context),
    )

    pretrained_resnet.log_dagster_run(context=context)


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="backbone_training",
)
def logged_backbone_model(
    context: AssetExecutionContext,
    dataset_metadata: dict[str, DatasetMetadata],
    evaluated_backbone_model: BaseAutoEncoder,
):
    """Asset to log the trained backbone model for the fingerprint calculation"""

    dataset_config = DatasetPipelineConfig(**dataset_metadata["train"].config)
    evaluated_backbone_model.sampling = dataset_config.get_sampling_config().model_dump()
    evaluated_backbone_model.cleaning = dataset_config.get_cleaning_config().model_dump()

    run_id = context.resources.mlflow_resource.mlflow_run_id
    evaluated_backbone_model.log_abstract_model(
        run_id=run_id,
        params=evaluated_backbone_model.to_params_dict(),
        tags=get_tags(context),
    )

    evaluated_backbone_model.log_dagster_run(context=context)
