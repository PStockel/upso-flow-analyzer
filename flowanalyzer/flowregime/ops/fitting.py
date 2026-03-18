"""Ops for flow feature model fitting."""

import numpy as np

from dagster import OpExecutionContext, op
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.mlflowutils import get_mlflow_run_id_from_context


@op(required_resource_keys={"output_storage", "mlflow_resource"})
def fit_flowfeature_model_op(
    context: OpExecutionContext,
    direct_signals: tuple[np.ndarray, np.ndarray] | None,
) -> None:
    """Fit and log FlowFeatureModel to MLflow.

    Initializes a FlowFeatureModel, fits it on the provided direct signal data,
    and logs the trained model to MLflow with appropriate tags and configuration.

    Args:
        context: Dagster op execution context providing resources and logging.
        direct_signals: Tuple of (ds_times, ds_amplitudes) arrays from signal extraction.
            If None, the op is skipped (configuration mode).
    """
    if direct_signals is None:
        context.log.info("Skipping model fitting (configuration mode or no data)")
        return

    ds_times, ds_amplitudes = direct_signals

    if len(ds_times) == 0:
        context.log.warning("No direct signal data available - skipping model fitting.")
        return

    context.log.info(f"Fitting FlowFeatureModel on {len(ds_times)} data points.")

    # Initialize model
    flowfeaturemodel = get_model_from_class(model_name="fr-flowfeature")

    # Fit model
    flowfeaturemodel.fit(ds_times=ds_times, ds_amplitudes=ds_amplitudes)

    # Log to MLflow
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

    context.log.info(f"FlowFeatureModel fitted and logged to MLflow (run_id: {mlflow_run_id})")
