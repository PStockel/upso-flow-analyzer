"""Inference assets for flow regime estimation"""

import numpy as np

from dagster import (
    AssetExecutionContext,
    asset,
)
from flowanalyzer.automation.flowregime import flowfeature_sensor_partitions
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.flow.feature import (
    save_features_to_parquet,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.flowregime.configs import FlowFeatureConfig, ModelConfig
from flowanalyzer.flowregime.ops.plotting import log_features_plot
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.model.utils import (
    get_model_from_class,
)


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_loaded_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> FlowFeatureModel | None:
    """Asset to load FlowFeatureModel."""

    if not context.resources.set_configuration:
        flowfeaturemodel = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )

        if flowfeaturemodel is None:
            context.log.error(f"No module found for model {config.registered_model_name} ")

        return flowfeaturemodel


@asset(
    required_resource_keys={
        "output_storage",
        "mlflow_resource",
        "set_configuration",
    },
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_flowfeature(
    context: AssetExecutionContext,
    fr_datahandler_files: list[EmatSensorDataFile],
    fr_direct_signals_loaded: tuple[np.ndarray, np.ndarray] | None,
    fr_loaded_model: FlowFeatureModel | None,
    config: FlowFeatureConfig,
):
    """Asset to generate flow features from EMAT sensor data batchwise."""
    if not context.resources.set_configuration:
        ds_times, ds_amplitudes = fr_direct_signals_loaded

        flow_features = fr_loaded_model.predict(
            ds_times=ds_times,
            ds_amplitudes=ds_amplitudes,
            period_of_interest_min=config.period_of_interest_min,
            period_of_interest_max=config.period_of_interest_max,
            min_cycle_count=config.min_cycle_count,
            window=config.window,
        )

        for key in fr_loaded_model.feature_calculators.keys():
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
            files=fr_datahandler_files,
            logger=context.log,
            job_name=context.job_name,
            output_storage=context.resources.output_storage,
            data_tag=config.data_tag,
        )

    context.log.info("Finished processing flow features.")
