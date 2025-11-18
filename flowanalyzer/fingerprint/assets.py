"""Assets for general fingerprint of EMAT sensor data."""

from dagster import AssetExecutionContext, asset

from flowanalyzer.fingerprint.configs import ModelConfig
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import check_sensorid_and_experimentid, get_model_from_class
from flowanalyzer.utils.dagsterutils import get_run_config
from flowanalyzer.utils.filenames import Jobnames


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="fingerprint_model",
)
def fp_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> BaseAutoEncoder | None:
    """Asset to load fingerprint model."""

    if not context.resources.set_configuration:
        fingerprint_model = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )
        if context.job_name == Jobnames.fingerprint_inference:
            run_config = get_run_config(context)
            check_sensorid_and_experimentid(
                run_config=run_config, model_name=fingerprint_model.registered_name
            )

        if fingerprint_model is None:
            context.log.error(f"No module found for model {config.registered_model_name} ")

        return fingerprint_model
