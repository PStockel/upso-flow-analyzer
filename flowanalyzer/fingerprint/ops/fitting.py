"""Ops for fingerprint model fitting pipeline.

This module contains op definitions for fitting fingerprint models, including:
- Transferring preprocessing configurations from base models
- Fitting normalization parameters
- Training fingerprint models
"""

from torch.utils.data import DataLoader

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.automation.decorators import (
    with_mlflow_config_saving,
    with_mlflow_parameter_saving,
)
from flowanalyzer.data.configs import (
    CleaningConfig,
    LoadMeasurementsConfig,
    SamplingConfig,
)
from flowanalyzer.data.sensor.bscan import BscanSampler, RawBscanDataset, collate_skip_none
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import FPPreprocessingConfig
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.normalizationbatched import fit_normalization_in_batches
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.utils.ioutils import check_batch_size_for_bscan
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


class InconsistentConfigurationError(Exception):
    """Exception raised when there is an inconsistency in configuration."""


@op(
    required_resource_keys={"fp_preprocessing_config", "mlflow_resource"},
    out={
        "loading_config": Out(),
        "cleaning_config": Out(),
        "sampling_config": Out(),
    },
)
@with_mlflow_config_saving
def transfer_preprocessing_configs_op(
    context: OpExecutionContext,
    fp_model: BaseAutoEncoder,
) -> tuple[
    Output[LoadMeasurementsConfig],
    Output[CleaningConfig],
    Output[SamplingConfig],
]:
    """Transfer preprocessing configs from base model to new MLflow run.

    Attempts to load configurations from the base model's MLflow run artifacts.
    If not found, falls back to preprocessing config from resources.
    The configs are automatically saved to the new MLflow run via decorator.

    Args:
        context: Dagster op execution context providing resources and logging.
        fp_model: The base fingerprint model containing run_id for config loading.

    Returns:
        Tuple containing LoadMeasurementsConfig, CleaningConfig, and SamplingConfig.
        These are automatically logged to MLflow by @with_mlflow_config_saving decorator.
    """
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config

    def load_config_or_fallback(config_class, fallback_getter, config_name):
        """Load config from model run or fallback to preprocessing config."""
        try:
            return load_config_from_run(
                config_class=config_class,
                run_id=fp_model.run_id,
                subdir="",
                logger=context.log,
            )
        except FileNotFoundError:
            context.log.info(
                f"{config_name} not found in model run artifacts. "
                "Using preprocessing config settings."
            )
            return fallback_getter()

    cleaning_config = load_config_or_fallback(
        config_class=CleaningConfig,
        fallback_getter=preprocessing_config.get_cleaning_config,
        config_name="CleaningConfig",
    )
    sampling_config = load_config_or_fallback(
        config_class=SamplingConfig,
        fallback_getter=preprocessing_config.get_sampling_config,
        config_name="SamplingConfig",
    )
    loading_config = load_config_or_fallback(
        config_class=LoadMeasurementsConfig,
        fallback_getter=preprocessing_config.get_load_measurements_config,
        config_name="LoadMeasurementsConfig",
    )

    return (
        Output(loading_config, output_name="loading_config"),
        Output(cleaning_config, output_name="cleaning_config"),
        Output(sampling_config, output_name="sampling_config"),
    )


@op(
    required_resource_keys={"output_storage", "fp_preprocessing_config", "mlflow_resource"},
)
@with_mlflow_parameter_saving
def fit_normalization_parameters_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder | None,
    loading_config: LoadMeasurementsConfig,
    cleaning_config: CleaningConfig,
    sampling_config: SamplingConfig,
) -> BscanNormalizationParams:
    """Fit normalization parameters to preprocessed sensor data.

    Creates a data loader from sensor files and fits normalization parameters
    using batched preprocessing (cleaning and sampling). Attempts to load
    existing normalization parameters from the base model's MLflow run.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to process.
        fp_model: Base fingerprint model (may contain existing normalization params).
        loading_config: Configuration for loading measurements from sensor files.
        cleaning_config: Configuration for cleaning sensor data.
        sampling_config: Configuration for sampling sensor data.

    Returns:
        Fitted BscanNormalizationParams with mean, max, and std values.

    Raises:
        InconsistentConfigurationError: If loaded normalization metric doesn't match config.
    """
    preprocessing_config: FPPreprocessingConfig = context.resources.fp_preprocessing_config

    batch_size = check_batch_size_for_bscan(
        sensor_files=sensor_files,
        measurements_to_load=preprocessing_config.measurements_to_load,
        batch_size_in=preprocessing_config.batch_size,
        logger=context.log,
        cleaned=False,
    )

    normalization_parameters = BscanNormalizationParams(
        metric=preprocessing_config.normalization_metric,
    )

    # Try to load existing normalization parameters if reset is not requested
    if not preprocessing_config.reset_parameters:
        try:
            normalization_parameters = load_parameters_from_run(
                run_id=fp_model.run_id,
                parameters_class=BscanNormalizationParams,
                subdir="",
                logger=context.log,
            )
            if normalization_parameters.metric != preprocessing_config.normalization_metric:
                raise InconsistentConfigurationError(
                    f"Normalization metric '{normalization_parameters.metric}' in loaded model "
                    f"does not match preprocessing configuration "
                    f"'metric = {preprocessing_config.normalization_metric}'."
                )
        except FileNotFoundError:
            context.log.info(
                "Normalization parameters not found in model run artifacts. "
                "Fitting new normalization parameters."
            )
            normalization_parameters = BscanNormalizationParams(
                metric=preprocessing_config.normalization_metric
            )

    # Create dataset and data loader
    dataset = RawBscanDataset(
        files=sensor_files,
        shuffle=True,
        measurements_to_load=loading_config.measurements_to_load,
        logger=context.log,
    )
    sampler = BscanSampler(
        dataset=dataset,
        fraction=preprocessing_config.sampling_fraction,
    )
    data_loader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=batch_size,
        collate_fn=collate_skip_none,
    )

    # Fit normalization parameters in batches
    normalization_parameters = fit_normalization_in_batches(
        data_loader=data_loader,
        cleaning_dict=cleaning_config.model_dump(),
        sampling_dict=sampling_config.model_dump(),
        logger=context.log,
        normalization_parameters=normalization_parameters,
    )

    return normalization_parameters
