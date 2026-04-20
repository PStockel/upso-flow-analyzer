"""Ops for flow feature inference."""

import numpy as np

from dagster import OpExecutionContext, op
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.flow.feature import save_features_to_parquet
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.flowregime.configs import FlowFeatureConfig, ModelConfig
from flowanalyzer.flowregime.core.plotting import log_features_plot
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.model.utils import get_model_from_class


@op(required_resource_keys={"mlflow_resource", "set_configuration"})
def load_flowfeature_model_op(
    context: OpExecutionContext,
    config: ModelConfig,
) -> FlowFeatureModel | None:
    """Load FlowFeatureModel from MLflow.

    Loads a trained FlowFeatureModel from MLflow registry using the provided
    configuration. Supports loading by run_id, version, or alias.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Model configuration with run_id, version, or alias.

    Returns:
        Loaded FlowFeatureModel or None if in configuration mode.

    Raises:
        ValueError: If the model cannot be loaded from MLflow (returns None).
    """
    if context.resources.set_configuration:
        context.log.info("Skipping model loading (configuration mode)")
        return None

    flowfeaturemodel = get_model_from_class(
        model_name=config.registered_model_name,
        run_id=config.run_id,
        version=config.version,
        alias=config.alias,
    )

    if flowfeaturemodel is None:
        raise ValueError(f"No model found for {config.registered_model_name}")

    return flowfeaturemodel


@op(required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"})
def predict_flowfeatures_op(
    context: OpExecutionContext,
    datahandler_files: list[EmatSensorDataFile],
    direct_signals: tuple[np.ndarray, np.ndarray] | None,
    model: FlowFeatureModel | None,
    config: FlowFeatureConfig,
) -> None:
    """Generate flow features using trained FlowFeatureModel.

    Applies the trained model to direct signal data to compute flow features
    and saves the results to parquet files. Optionally logs feature plots
    to MLflow.

    Args:
        context: Dagster op execution context providing resources and logging.
        datahandler_files: List of input datahandler files for timestamp tracking.
        direct_signals: Tuple of (ds_times, ds_amplitudes) arrays from signal extraction.
        model: Loaded FlowFeatureModel for prediction.
        config: Flow feature configuration with prediction parameters.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping flow feature prediction (configuration mode)")
        return

    if direct_signals is None:
        context.log.warning("No direct signals provided - skipping prediction.")
        return

    if model is None:
        context.log.error("No model provided - cannot predict flow features.")
        return

    ds_times, ds_amplitudes = direct_signals

    if len(ds_times) == 0:
        context.log.warning("Empty direct signals - skipping prediction.")
        return

    context.log.info(f"Predicting flow features for {len(ds_times)} data points.")

    flow_features = model.predict(
        ds_times=ds_times,
        ds_amplitudes=ds_amplitudes,
        period_of_interest_min=config.period_of_interest_min,
        period_of_interest_max=config.period_of_interest_max,
        min_cycle_count=config.min_cycle_count,
        window=config.window,
    )

    for key in model.feature_calculators.keys():
        save_features_to_parquet(
            data_storage=context.resources.output_storage,
            features=flow_features[key],
            feature_key=key,
            filedir=[key, config.data_tag],
            logger=context.log,
            job_name=context.job_name,
        )

        if config.log_feature_plots:
            log_features_plot(
                features=flow_features[key],
                feature_key=key,
                ylabel=f"{key.capitalize()} [a.u.]",
            )

    update_processed_timestamps(
        files=datahandler_files,
        logger=context.log,
        job_name=context.job_name,
        run_id=model.run_id,
        output_storage=context.resources.output_storage,
        data_tag=config.data_tag,
    )

    context.log.info("Finished processing flow features.")
