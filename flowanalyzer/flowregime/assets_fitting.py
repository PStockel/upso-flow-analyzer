"""Fitting assets for flow regime estimation"""

import numpy as np

from dagster import (
    AssetExecutionContext,
    Output,
    asset,
)
from flowanalyzer.automation.flowregime import flowfeature_sensor_partitions
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.model.utils import set_model_name_tag
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run_config,
)
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_trained_model(
    context: AssetExecutionContext,
    fr_direct_signals_loaded: tuple[np.ndarray, np.ndarray],
    fr_model: FlowFeatureModel,
):
    """Asset to fit the flow stflowfeature parameters to preprocessed sensor data."""

    ds_times, ds_amplitudes = fr_direct_signals_loaded

    fr_model.fit(ds_times=ds_times, ds_amplitudes=ds_amplitudes)

    return Output(fr_model)


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_logged_model(
    context: AssetExecutionContext,
    fr_trained_model: FlowFeatureModel,
):
    """Asset to save the FlowFeatureModel instance to mflow."""
    mlflow_run_id = context.resources.mlflow_resource.mlflow_run_id

    run_config = get_run_config(context)
    log_abstract_model(
        model=fr_trained_model,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=fr_trained_model,
        job_config=run_config,
        logger=context.log,
    )
    log_dagster_run_config(config=run_config)

    fr_trained_model.log_model(artifact_path=fr_trained_model.__class__.__name__)
