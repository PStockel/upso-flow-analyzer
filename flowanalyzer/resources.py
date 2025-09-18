"""This file contains Dagster resources for managing input and output data storage."""

import os

import mlflow
from dagster import AssetExecutionContext, Config, resource

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.utils.filenames import Dirnames


class ResourceConfig(Config):
    """Base class for resource configurations."""

    @classmethod
    def from_context(cls, context: AssetExecutionContext):
        """Extracts configuration from the context."""
        config_dict = context.resource_config or {}
        return cls(**config_dict)


class ConfigurationStorageConfig(ResourceConfig):
    """Configuration for setting the job configuration."""

    input_base_path: str = os.getenv("OUTPUT_DATA_LOCATION")


class SetJobConfigurationConfig(ResourceConfig):
    """Configuration for setting the job configuration."""

    set_config: bool = False


class EmptyProcessedConfig(ResourceConfig):
    """Configuration for emptying the processed files list."""

    empty_processed: bool = False


class InputStorageConfig(ResourceConfig):
    """Configuration for input data storage."""

    input_base_path: str = os.getenv("INPUT_DATA_LOCATION")
    sensor_id: str = "rofm-n01-0006"
    experiment_id: str = "LCU_Foster_Separator_801"


class OutputStorageConfig(ResourceConfig):
    """Configuration for output data storage."""

    output_base_path: str = os.getenv("OUTPUT_DATA_LOCATION")
    sensor_id: str = "rofm-n01-0006"
    experiment_id: str = "LCU_Foster_Separator_801"


class ReferenceStorageConfig(ResourceConfig):
    """Configuration for reference data storage."""

    reference_base_path: str = os.getenv("REFERENCE_DATA_LOCATION")
    separator_id: str = "LCU_Foster_Separator_801"
    experiment_id: str = "default_experiment"


class ReferenceOutputStorageConfig(ResourceConfig):
    """Configuration for reference data storage."""

    reference_out_base_path: str = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")
    separator_id: str = "LCU_Foster_Separator_801"


class ModelStorageConfig(ResourceConfig):
    """Configuration for model data storage."""

    model_base_path: str = os.getenv("MODEL_LOCATION")


@resource(config_schema=SetJobConfigurationConfig.to_config_schema())
def set_configuration(context: AssetExecutionContext) -> bool:
    """Asset to create a data storage instance pointing to the input data path."""
    config = SetJobConfigurationConfig.from_context(context)
    return config.set_config


@resource(config_schema=EmptyProcessedConfig.to_config_schema())
def empty_processed(context: AssetExecutionContext) -> bool:
    """Asset to create a data storage instance pointing to the input data path."""
    config = EmptyProcessedConfig.from_context(context)
    return config.empty_processed


@resource(config_schema=ConfigurationStorageConfig.to_config_schema())
def configuration_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the configuration data path."""
    config = ConfigurationStorageConfig.from_context(context)
    data_path = get_joined_path(config.input_base_path, [Dirnames.sensor_configurations])
    storage = create_data_storage(data_path)
    return storage


class MLflowConfig(ResourceConfig):
    """Configuration for MLflow tracking."""

    tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    artifact_location: str = os.getenv("MLFLOW_ARTIFACT_LOCATION", "./data/models")
    experiment_name: str = "Default"
    system_metric_logging: str = os.getenv("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "false")


@resource(config_schema=InputStorageConfig.to_config_schema())
def input_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the input data path."""
    config = InputStorageConfig.from_context(context)
    data_path = get_joined_path(
        config.input_base_path, [config.sensor_id, "wf", config.experiment_id]
    )
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=OutputStorageConfig.to_config_schema())
def output_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the output data path."""
    config = OutputStorageConfig.from_context(context)
    data_path = get_joined_path(config.output_base_path, [config.sensor_id, config.experiment_id])
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ReferenceStorageConfig.to_config_schema())
def reference_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the reference data path."""
    config = ReferenceStorageConfig.from_context(context)
    data_path = get_joined_path(
        config.reference_base_path, [config.separator_id, config.experiment_id]
    )
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ReferenceOutputStorageConfig.to_config_schema())
def reference_output_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the reference output data path."""
    config = ReferenceOutputStorageConfig.from_context(context)
    data_path = get_joined_path(config.reference_out_base_path, [config.separator_id])
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ModelStorageConfig.to_config_schema())
def model_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the model data path."""
    config = ModelStorageConfig.from_context(context)
    storage = create_data_storage(config.model_base_path)
    return storage


@resource(config_schema=MLflowConfig.to_config_schema())
def mlflow_resource(context: AssetExecutionContext) -> mlflow:
    """Asset to create an MLflow client instance."""
    config = MLflowConfig.from_context(context)
    mlflow.set_tracking_uri(config.tracking_uri)
    if mlflow.get_experiment_by_name(config.experiment_name) is None:
        mlflow.create_experiment(
            config.experiment_name,
            artifact_location=config.artifact_location,
        )
    else:
        mlflow.set_experiment(config.experiment_name)
    os.environ["MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING"] = config.system_metric_logging
    mlflow.set_experiment(config.experiment_name)
    return mlflow
