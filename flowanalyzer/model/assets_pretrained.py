"""Asset for the pretrained model registration"""

from dagster import AssetExecutionContext, asset

from flowanalyzer.model.configs_pretrained import PretrainedResNetConfig, PretrainedViTConfig
from flowanalyzer.model.fingerprint.resnetencoder import ResNetAutoEncoder
from flowanalyzer.model.fingerprint.vitencoder import ViTAutoEncoder
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run
from flowanalyzer.utils.dagsterutils import get_tags


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="fingerprint_model",
)
def pretrained_resnet(
    context: AssetExecutionContext,
    config: PretrainedResNetConfig,
):
    """Asset to load the pretrained ResNet model for the fingerprint calculation"""

    encoder = ResNetAutoEncoder(
        name=config.model_name,
    )

    encoder.log_model(
        input_tensor=None,
        artifact_path=config.model_name,
    )

    context.log.info("Logging pretrained ResNet model to MLflow")
    run_id = context.resources.mlflow_resource.mlflow_run_id
    log_abstract_model(
        model=encoder,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)
    return encoder


@asset(
    required_resource_keys={"mlflow_resource"},
    group_name="fingerprint_model",
)
def pretrained_vit(
    context: AssetExecutionContext,
    config: PretrainedViTConfig,
):
    """Asset to load the pretrained Vit model for the fingerprint calculation"""

    encoder = ViTAutoEncoder(
        name=config.model_name,
    )

    encoder.log_model(
        input_tensor=None,
        artifact_path=config.model_name,
    )

    context.log.info("Logging pretrained ViT model to MLflow")
    run_id = context.resources.mlflow_resource.mlflow_run_id
    log_abstract_model(
        model=encoder,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)
    return encoder
