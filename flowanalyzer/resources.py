"""This file contains Dagster resources for managing input and output data storage."""

import os

from dagster import AssetExecutionContext, Config, resource

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path


class ResourceConfig(Config):
    """Base class for resource configurations."""

    @classmethod
    def from_context(cls, context: AssetExecutionContext):
        """Extracts configuration from the context."""
        config_dict = context.resource_config or {}
        return cls(**config_dict)


class SetJobConfigurationConfig(ResourceConfig):
    """Configuration for setting the job configuration."""

    set_config: bool = False


class EmptyProcessedConfig(ResourceConfig):
    """Configuration for emptying the processed files list."""

    empty_processed: bool = False


class SensorConfigurationStorageConfig(ResourceConfig):
    """Configuration for setting the job configuration."""

    sensor_config_base_path: str = os.getenv("OUTPUT_DATA_LOCATION")
    output_folder: str = "sensor_configurations"


class InputStorageConfig(ResourceConfig):
    """Configuration for input data storage."""

    input_base_path: str = os.getenv("INPUT_DATA_LOCATION")
    sensor_id: str = "rofm-emat-n01-0008"
    experiment_id: str = "LCU_Foster_Separator_801"


class OutputStorageConfig(ResourceConfig):
    """Configuration for output data storage."""

    output_base_path: str = os.getenv("OUTPUT_DATA_LOCATION")
    sensor_id: str = "rofm-emat-n01-0008"
    experiment_id: str = "LCU_Foster_Separator_801"


class ReferenceStorageConfig(ResourceConfig):
    """Configuration for reference data storage."""

    reference_base_path: str = os.getenv("REFERENCE_DATA_LOCATION")
    separator_id: str = "default_separator"
    experiment_id: str = "default_experiment"


class ReferenceOutputStorageConfig(ResourceConfig):
    """Configuration for reference data storage."""

    reference_out_base_path: str = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")
    separator_id: str = "default_separator"
    experiment_id: str = "default_experiment"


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


@resource(config_schema=SensorConfigurationStorageConfig.to_config_schema())
def sensor_configuration_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the sensor configuration data path."""
    config = SensorConfigurationStorageConfig.from_context(context)
    data_path = get_joined_path(config.sensor_config_base_path, [config.output_folder])
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=InputStorageConfig.to_config_schema())
def input_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the input data path."""
    config = InputStorageConfig.from_context(context)
    data_path = get_joined_path(config.input_base_path, [config.sensor_id, config.experiment_id])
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
    data_path = get_joined_path(
        config.reference_out_base_path, [config.separator_id, config.experiment_id]
    )
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ModelStorageConfig.to_config_schema())
def model_storage(context: AssetExecutionContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the model data path."""
    config = ModelStorageConfig.from_context(context)
    storage = create_data_storage(config.model_base_path)
    return storage
