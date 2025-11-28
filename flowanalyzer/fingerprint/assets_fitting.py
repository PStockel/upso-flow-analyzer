"""Assets for fitting fingerprint model parameters."""

from pathlib import Path

from dagster import (
    AssetExecutionContext,
    AssetOut,
    Output,
    asset,
    multi_asset,
)
from torch.utils.data import DataLoader

from flowanalyzer.automation.decorators import (
    with_mlflow_config_saving,
    with_mlflow_parameter_saving,
)
from flowanalyzer.automation.hooks import (
    failure_hook_cleanup_job_run_folder,
    success_hook_cleanup_job_run_folder,
)
from flowanalyzer.data.configs import (
    CleaningConfig,
    LoadMeasurementsConfig,
    SamplingConfig,
)
from flowanalyzer.data.sensor.bscan import BScan, BscanDataset, BscanSampler, RawBscanDataset
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig, ModelLoggingConfig
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches
from flowanalyzer.fingerprint.ops.postprocessing import EmbeddingPostprocessionParameters
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.registry import register_fingerprintfitting_run
from flowanalyzer.model.utils import set_model_name_tag
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run_config,
    log_sensor_data,
)
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.ioutils import check_batch_size
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


class InconsistentConfigurationError(Exception):
    """Exception raised when there is an inconsistency in configuration."""

    pass


@multi_asset(
    required_resource_keys={"fp_preprocessing_config", "mlflow_resource"},
    group_name="fingerprint_fitting",
    outs={
        "fp_bscan_loading_config": AssetOut(),
        "fp_bscan_cleaning_config": AssetOut(),
        "fp_bscan_sampling_config": AssetOut(),
    },
)
@with_mlflow_config_saving
def fp_save_fitting_configs(context, fp_model: BaseAutoEncoder):
    """Asset to save the fitting configs used for preprocessing."""

    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config
    try:
        cleaning_config = load_config_from_run(
            config_class=CleaningConfig,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )
    except FileNotFoundError:
        context.log.info(
            "CleaningConfig not found in model run artifacts. Using preprocessing config settings.",
        )
        cleaning_config = preprocessing_config.get_cleaning_config()
    try:
        sampling_config = load_config_from_run(
            config_class=SamplingConfig,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )
    except FileNotFoundError:
        context.log.info(
            "SamplingConfig not found in model run artifacts. Using preprocessing config settings.",
        )
        sampling_config = preprocessing_config.get_sampling_config()
    try:
        load_measurements_config = load_config_from_run(
            config_class=LoadMeasurementsConfig,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )
    except FileNotFoundError:
        context.log.info(
            "LoadMeasurementsConfig not found in model run artifacts."
            " Using preprocessing config settings.",
        )
        load_measurements_config = preprocessing_config.get_load_measurements_config()

    yield Output(load_measurements_config, output_name="fp_bscan_loading_config")
    yield Output(cleaning_config, output_name="fp_bscan_cleaning_config")
    yield Output(sampling_config, output_name="fp_bscan_sampling_config")


@multi_asset(
    required_resource_keys={"output_storage", "fp_preprocessing_config", "mlflow_resource"},
    group_name="fingerprint_fitting",
    outs={
        "fp_preprocessed_bscans": AssetOut(),
        "fp_normalization_parameters": AssetOut(),
    },
    hooks={
        failure_hook_cleanup_job_run_folder,
    },
)
@with_mlflow_parameter_saving
def fp_fit_normalization(  # noqa: PLR0913
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder | None,
    fp_bscan_loading_config: LoadMeasurementsConfig,
    fp_bscan_cleaning_config: CleaningConfig,
    fp_bscan_sampling_config: SamplingConfig,
):
    """Asset to fit normalization parameters to preprocessed sensor data."""
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config
    batch_size = check_batch_size(
        sensor_files=sensor_files,
        measurements_to_load=preprocessing_config.measurements_to_load,
        batch_size_in=preprocessing_config.batch_size,
        logger=context.log,
        cleaned=False,
    )

    normalization_parameters = NormalizationParameters(
        metric=preprocessing_config.normalization_metric,
    )
    if not preprocessing_config.reset_parameters:
        try:
            normalization_parameters = load_parameters_from_run(
                run_id=fp_model.run_id,
                parameters_class=NormalizationParameters,
                subdir="",
                logger=context.log,
            )
            if normalization_parameters.metric != preprocessing_config.normalization_metric:
                raise InconsistentConfigurationError(
                    f"Normalization metric '{normalization_parameters.metric}' in loaded model "
                    f"does not match preprocessing configuration "
                    f"'metric = {preprocessing_config.normalization_metric}'.",
                )
        except FileNotFoundError:
            context.log.info(
                "Normalization parameters not found in model run artifacts. "
                "Fitting new normalization parameters.",
            )
            normalization_parameters = NormalizationParameters(
                metric=preprocessing_config.normalization_metric
            )

    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=fp_bscan_loading_config.measurements_to_load,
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
        cleaning_dict=fp_bscan_cleaning_config.model_dump(),
        sampling_dict=fp_bscan_sampling_config.model_dump(),
        data_storage=context.resources.output_storage,
        subdir=Path(context.job_name, Dirnames.temp_run(context.run_id)),
        logger=context.log,
        normalization_parameters=normalization_parameters,
        save=preprocessing_config.fit_postprocessing,
    )
    yield Output(normalization_parameters, output_name="fp_normalization_parameters")
    yield Output(preprocessed_bscans, output_name="fp_preprocessed_bscans")


@multi_asset(
    required_resource_keys={"output_storage", "fp_preprocessing_config", "mlflow_resource"},
    group_name="fingerprint_fitting",
    outs={
        "fp_postprocessing_parameters": AssetOut(),
    },
    hooks={
        success_hook_cleanup_job_run_folder,
        failure_hook_cleanup_job_run_folder,
    },
)
@with_mlflow_parameter_saving
def fp_fit_postprocessing(
    context: AssetExecutionContext,
    fp_model: BaseAutoEncoder,
    fp_preprocessed_bscans: list[EmatSensorDataFile],
    fp_normalization_parameters: NormalizationParameters,
    fp_bscan_loading_config: LoadMeasurementsConfig,
):
    """
    Asset to calculate postprocessing parameters on preprocessed, normalized
    and embedded EMAT sensor data
    """
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config

    postprocessing_parameters = EmbeddingPostprocessionParameters(
        dims_to_keep=preprocessing_config.pca_dims_to_keep,
    )
    if not preprocessing_config.reset_parameters:
        postprocessing_parameters = load_parameters_from_run(
            parameters_class=EmbeddingPostprocessionParameters,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )

    if not preprocessing_config.fit_postprocessing:
        context.log.info(
            "Skipping postprocessing parameter fitting as fit_postprocessing is set to False.",
        )
    else:
        batch_size = check_batch_size(
            sensor_files=fp_preprocessed_bscans,
            measurements_to_load=fp_bscan_loading_config.measurements_to_load,
            batch_size_in=preprocessing_config.batch_size,
            logger=context.log,
            cleaned=True,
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
                f"Updating Postprocessing Parameters with batch {batch_idx + 1} / "
                f"{len(data_loader)}",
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


@asset(required_resource_keys={"mlflow_resource"}, group_name="fingerprint_model")
def fp_model_logged(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder,
    config: ModelLoggingConfig,
):
    """Asset to save the fingerprint model to mflow."""
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id

    run_config = get_run_config(context)
    log_abstract_model(
        model=fp_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    model_name = set_model_name_tag(
        job_name=context.job_name,
        model=fp_model,
        job_config=run_config,
        logger=context.log,
    )
    log_dagster_run_config(config=run_config)

    log_sensor_data(input_list=sensor_files)
    fp_model.log_model()

    if model_name and config.register_model:
        register_fingerprintfitting_run(
            jobname=context.job_name,
            dagster_run_id=context.dagster_run.run_id,
            mlflow_run_id=mlflow_run_id,
            model_name=model_name,
            run_config=run_config,
            model=fp_model,
        )
