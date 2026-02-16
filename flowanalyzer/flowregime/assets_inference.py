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
from flowanalyzer.flowregime.configs import FlowFeatureConfig
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.utils.filenames import Dirnames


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
    fr_model: FlowFeatureModel | None,
    config: FlowFeatureConfig,
):
    """Asset to generate flow features from EMAT sensor data batchwise."""
    if not context.resources.set_configuration:
        ds_times, ds_amplitudes = fr_direct_signals_loaded

        flow_features = fr_model.predict(
            ds_times=ds_times,
            ds_amplitudes=ds_amplitudes,
            period_of_interest_min=config.period_of_interest_min,
            period_of_interest_max=config.period_of_interest_max,
            min_cycle_count=config.min_cycle_count,
        )

        flow_stability_key = "flow_stability"
        if flow_stability_key in config.feature_keys:
            flow_stabilities = flow_features[flow_stability_key]

            save_features_to_parquet(
                data_storage=context.resources.output_storage,
                features=flow_stabilities,
                feature_key=flow_stability_key,
                filedir=[Dirnames.flowstability, config.data_tag],
                logger=context.log,
                job_name=context.job_name,
            )

        liquid_coverage_key = "liquid_coverage"
        if liquid_coverage_key in config.feature_keys:
            liquid_coverages = flow_features[liquid_coverage_key]

            save_features_to_parquet(
                data_storage=context.resources.output_storage,
                features=liquid_coverages,
                feature_key=liquid_coverage_key,
                filedir=[Dirnames.liquidcoverage, config.data_tag],
                logger=context.log,
                job_name=context.job_name,
            )

        update_processed_timestamps(
            files=fr_datahandler_files,
            logger=context.log,
            job_name=context.job_name,
            output_storage=context.resources.output_storage,
            data_tag=config.data_tag,
        )

    context.log.info("Finished processing flow features.")
