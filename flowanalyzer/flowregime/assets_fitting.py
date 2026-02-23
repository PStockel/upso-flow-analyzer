"""Fitting assets for flow regime estimation"""

import numpy as np

from dagster import (
    AssetExecutionContext,
    asset,
)
from flowanalyzer.automation.flowregime import flowfeature_sensor_partitions
from flowanalyzer.flowregime.configs import ModelConfig
from flowanalyzer.model.utils import (
    get_model_from_class,
    set_model_name_tag,
)
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run_config,
)
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.mlflowutils import get_mlflow_run_id_from_context


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_model(
    context: AssetExecutionContext,
    fr_direct_signals_loaded: tuple[np.ndarray, np.ndarray],
    config: ModelConfig,
):
    """Asset to initiate, fit and log the FlowFeatureModel instance to mflow."""

    ds_times, ds_amplitudes = fr_direct_signals_loaded

    flowfeaturemodel = get_model_from_class(
        model_name="fr-flowfeature",
    )

    if flowfeaturemodel is None:
        context.log.error(f"No module found for model {config.registered_model_name} ")

    flowfeaturemodel.fit(ds_times=ds_times, ds_amplitudes=ds_amplitudes)

    mlflow_run_id = get_mlflow_run_id_from_context(context=context)

    run_config = get_run_config(context)
    log_abstract_model(
        model=flowfeaturemodel,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=flowfeaturemodel,
        job_config=run_config,
        logger=context.log,
    )
    log_dagster_run_config(config=run_config)
