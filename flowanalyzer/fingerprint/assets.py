"""Assets for general fingerprint of EMAT sensor data."""

from dagster import AssetExecutionContext, asset

from flowanalyzer.fingerprint.configs import (
    ModelConfig,
)
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import get_model_from_class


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
            model_class=config.model_class,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )
        if fingerprint_model is None:
            context.log.error(
                f"No module found for model {config.registered_model_name} "
                f"of class {config.model_class} and version {config.version}.",
            )

        return fingerprint_model
