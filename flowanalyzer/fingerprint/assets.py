"""Assets for fingerprint fitting of EMAT sensor data."""

import numpy as np
from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset
from torch.utils.data import DataLoader

from flowanalyzer.data.sensor.bscan import (
    BScan,
    BscanDataset,
    BscanSampler,
    RawBscanDataset,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import (
    FPPreprocessingConfig,
    ModelConfig,
)
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches
from flowanalyzer.fingerprint.ops.postprocessing import PostprocessingParameters
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run, log_sensor_data
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.ioutils import check_batch_size, get_max_batch_size


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="fingerprint_model",
)
def fp_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> BaseAutoEncoder | None:
    """Asset to load fingerprint model."""

    if not context.resources.set_configuration:
        fingerprint_model = get_model_from_class(
            model_name=config.registered_model_name,
            model_class=config.model_class,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )
        if fingerprint_model is None:
            context.log.error(
                f"No module found for model {config.registered_model_name} "
                f"of class {config.model_class} and version {config.version}.",
            )

        return fingerprint_model


@multi_asset(
    required_resource_keys={"output_storage", "fp_preprocessing_config"},
    group_name="fingerprint_fitting",
    outs={
        "fp_preprocessed_bscans": AssetOut(),
        "fp_normalization_parameters": AssetOut(),
        "fp_bscan_loading_dict": AssetOut(),
    },
)
def fp_fit_normalization(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    sensor_files_dict: dict,
    fp_model: BaseAutoEncoder | None,
):
    """Asset to fit normalization parameters to preprocessed sensor data."""
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config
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
    if fp_model is not None and not preprocessing_config.reset_parameters:
        if fp_model.normalization_parameters is not None:
            normalization_parameters = fp_model.normalization_parameters

    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=preprocessing_config.measurements_to_load,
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
    normalization_parameters, preprocessed_bscans = fit_normalization_in_batches(
        data_loader=data_loader,
        cleaning_dict=preprocessing_config.get_cleaning_config().model_dump(),
        sampling_dict=preprocessing_config.get_sampling_config().model_dump(),
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
        normalization_parameters=normalization_parameters,
        save=preprocessing_config.fit_postprocessing,
    )
    bscans_loading_dict = {**sensor_files_dict, **preprocessing_config.model_dump()}
    yield Output(normalization_parameters, output_name="fp_normalization_parameters")
    yield Output(preprocessed_bscans, output_name="fp_preprocessed_bscans")
    yield Output(bscans_loading_dict, output_name="fp_bscan_loading_dict")


@multi_asset(
    required_resource_keys={"output_storage", "fp_preprocessing_config"},
    group_name="fingerprint_fitting",
    outs={
        "fp_postprocessing_parameters": AssetOut(),
        "fp_bscan_cleaning_dict": AssetOut(),
        "fp_bscan_sampling_dict": AssetOut(),
    },
)
def fp_fit_postprocessing(
    context: AssetExecutionContext,
    fp_model: BaseAutoEncoder,
    fp_preprocessed_bscans: list[EmatSensorDataFile],
    fp_normalization_parameters: NormalizationParameters,
    fp_bscan_loading_dict: dict,
):
    """
    Asset to calculate postprocessing parameters on preprocessed, normalized
    and embedded EMAT sensor data
    """
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config
    if fp_model.cleaning:
        cleaning_dict = fp_model.cleaning
    else:
        cleaning_dict = preprocessing_config.get_cleaning_config().model_dump()
    if fp_model.sampling:
        sampling_dict = fp_model.sampling
    else:
        sampling_dict = preprocessing_config.get_sampling_config().model_dump()

    if fp_model.postprocessing_parameters is None or preprocessing_config.reset_parameters:
        postprocessing_parameters = PostprocessingParameters(
            dims_to_keep=preprocessing_config.pca_dims_to_keep
        )
    else:
        postprocessing_parameters = fp_model.postprocessing_parameters

    if not preprocessing_config.fit_postprocessing:
        context.log.info(
            "Skipping postprocessing parameter fitting as fit_postprocessing is set to False.",
        )
    else:
        batch_size = check_batch_size(
            sensor_file=fp_preprocessed_bscans[-1],
            measurements_to_load=fp_bscan_loading_dict["measurements_to_load"],
            batch_size_in=preprocessing_config.batch_size,
            logger=context.log,
            cleaned_file=True,
        )
        dataset = BscanDataset(
            files=fp_preprocessed_bscans,
            shuffle=True,
            measurements_to_load=preprocessing_config.measurements_to_load,
            dataset_metadata=None,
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
        for batch_idx, bscans_batched in enumerate(data_loader):
            context.log.info(
                f"Updating Postprocessing Parameters with batch {batch_idx} / {len(data_loader)}"
            )
            bscans_batched: list[BScan]
            bscans_normalized = normalize_emat_sensor_data(
                bscans=bscans_batched,
                normalization_parameters=fp_normalization_parameters,
                logger=context.log,
            )
            bscans_channeled = fp_model.channel_bscans(bscans_normalized)
            embeddings = fp_model.embed_bscans(bscans_channeled)

            postprocessing_parameters.update(
                embeddings=embeddings,
                logger=context.log,
            )

        max_dims = len(postprocessing_parameters.embedding_list)
        if preprocessing_config.pca_dims_to_keep > max_dims:
            raise Exception(
                f"Numbers of requested PCA dimensions greater than training samples. "
                f"Got dims_to_keep: {preprocessing_config.pca_dims_to_keep} and n_samples: "
                f"{max_dims}. Try executing job 'postprocessing_train' with more than "
                f"{preprocessing_config.pca_dims_to_keep} training samples.",
            )

    yield Output(postprocessing_parameters, output_name="fp_postprocessing_parameters")
    yield Output(cleaning_dict, output_name="fp_bscan_cleaning_dict")
    yield Output(sampling_dict, output_name="fp_bscan_sampling_dict")


@asset(required_resource_keys={"mlflow_resource"}, group_name="fingerprint_model")
def fp_model_logged(  # noqa: PLR0913
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder,
    fp_normalization_parameters: NormalizationParameters,
    fp_postprocessing_parameters: PostprocessingParameters,
    fp_bscan_cleaning_dict: dict,
    fp_bscan_sampling_dict: dict,
    fp_bscan_loading_dict: dict,
):
    """Asset to save the fingerprint model to mflow."""

    fp_model.normalization_parameters = fp_normalization_parameters
    fp_model.postprocessing_parameters = fp_postprocessing_parameters
    fp_model.sampling = fp_bscan_sampling_dict
    fp_model.cleaning = fp_bscan_cleaning_dict
    fp_model.emat_loading = fp_bscan_loading_dict
    run_id = context.resources.mlflow_resource.mlflow_run_id

    log_abstract_model(
        model=fp_model,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)

    log_sensor_data(input_list=sensor_files)
    fp_model.log_model()
