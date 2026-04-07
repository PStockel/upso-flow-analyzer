"""Ops for pretrained model registration to MLflow."""

from dagster import OpExecutionContext, op
from flowanalyzer.model.configs import PretrainedModelConfig
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags
from flowanalyzer.utils.mlflowutils import get_mlflow_run_id_from_context


@op(required_resource_keys={"mlflow_resource"})
def register_pretrained_backbone_op(
    context: OpExecutionContext,
    config: PretrainedModelConfig,
) -> str:
    """Register pretrained backbone model to MLflow.

    This op loads a pretrained backbone model (e.g., PretrainedResNetAutoEncoder
    or PretrainedViTAutoEncoder) and registers it to MLflow with appropriate
    versioning and tagging.

    Args:
        context: Dagster execution context providing resources and logging.
        config: Configuration containing model name and optional model constructor parameters.

    Returns:
        MLflow run ID where the model was registered.
    """
    encoder: BaseAutoEncoder = get_model_from_class(
        model_name=config.model_name,
        **config.model_params,
    )

    encoder.log_model(
        input_tensor=None,
    )

    context.log.info(f"Logging pretrained {config.model_name} model to MLflow")
    run_id = get_mlflow_run_id_from_context(context)

    run_config = get_run_config(context=context)
    log_abstract_model(
        model=encoder,
        run_id=run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=encoder,
        job_config=run_config,
        logger=context.log,
    )

    log_dagster_run_config(config=run_config)

    return run_id
