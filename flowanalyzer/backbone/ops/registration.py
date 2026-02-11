"""Ops for pretrained model registration to MLflow."""

from dagster import OpExecutionContext, op
from flowanalyzer.model.configs import PretrainedModelConfig
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedresnetencoder import PretrainedResNetAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedvitencoder import PretrainedViTAutoEncoder
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags

# TODO: Caution! this is never used! (transferred from asset to op, where it is not used either)
PRETRAINED_CLASSES = {
    "pretrainedresnet": PretrainedResNetAutoEncoder,
    "pretrainedvit": PretrainedViTAutoEncoder,
}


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
        config: Configuration containing model name.

    Returns:
        MLflow run ID where the model was registered.
    """
    encoder: BaseAutoEncoder = get_model_from_class(
        model_name=config.model_name,
    )

    encoder.log_model(
        input_tensor=None,
    )

    context.log.info(f"Logging pretrained {config.model_name} model to MLflow")
    run_id = context.resources.mlflow_resource.mlflow_run_id

    run_config = get_run_config(context=context)
    log_abstract_model(
        model=encoder,
        run_id=run_id,
        tags=get_tags(context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=encoder,
        job_config=run_config,
        logger=context.log,
    )

    log_dagster_run_config(run_config)

    return run_id
