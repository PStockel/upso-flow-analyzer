"""Asset for the pretrained model registration"""

from dagster import AssetExecutionContext, asset
from flowanalyzer.model.configs import PretrainedModelConfig
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedresnetencoder import PretrainedResNetAutoEncoder
from flowanalyzer.model.fingerprint.pretrainedvitencoder import PretrainedViTAutoEncoder
from flowanalyzer.model.utils import get_model_from_class, set_model_name_tag
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run_config
from flowanalyzer.utils.dagsterutils import get_run_config, get_tags


# TODO: Caution! this is never used!
PRETRAINED_CLASSES = {
    "pretrainedresnet": PretrainedResNetAutoEncoder,
    "pretrainedvit": PretrainedViTAutoEncoder,
}


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="fingerprint_model",
)
def pretrained_backbone(
    context: AssetExecutionContext,
    config: PretrainedModelConfig,
):
    """Asset to load the pretrained backbone model for the fingerprint calculation"""

    encoder: BaseAutoEncoder = get_model_from_class(
        model_name=config.model_name,
    )

    encoder.log_model(
        input_tensor=None,
    )

    context.log.info(f"Logging pretrained {config.model_name} model to MLflow")
    run_id = context.resources.mlflow_resource.mlflow_run_id

    run_config = get_run_config(context)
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

    return encoder
