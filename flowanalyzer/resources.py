"""This file contains Dagster resources for managing input and output data storage."""

import os
from contextlib import contextmanager

from dagster_mlflow import mlflow_tracking

from dagster import (
    Config,
    ConfigurableResource,
    InitResourceContext,
    resource,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.datastorage.utils import STORAGE_ENV_VAR_BY_KEY
from flowanalyzer.utils.dagsterutils import get_experiment_name
from flowanalyzer.utils.filenames import Dirnames, Jobnames
from flowanalyzer.utils.mlflowutils import ConfiguredDagsterMlflow, set_mlflow_run_name


class ResourceConfig(Config):
    """Base class for resource configurations."""

    @classmethod
    def from_context(cls, context: InitResourceContext):
        """Extracts configuration from the context."""
        config_dict = context.resource_config or {}
        return cls(**config_dict)


class ConfigurationStorageConfig(ResourceConfig):
    """Configuration for setting the job configuration."""

    input_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["configuration_storage"])


class SetJobConfigurationConfig(ResourceConfig):
    """Configuration for setting the job configuration."""

    save_as_sensor_config: bool = False


class EmptyProcessedConfig(ResourceConfig):
    """Configuration for emptying the processed files list."""

    empty_processed: bool = False


class DatasetStorageConfig(ResourceConfig):
    """Configuration for dataset storage."""

    dataset_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["dataset_storage"])


class CameraReferenceStorageConfig(ResourceConfig):
    """Configuration for camera storage."""

    reference_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_storage"])
    experiment_id: str = "test_data"


class EmatInputStorageConfig(ResourceConfig):
    """Configuration for input data storage."""

    input_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["emat_input_storage"])
    sensor_id: str = "rofm-n01-0006"
    subfolder: str = "wf"
    experiment_id: str = "LCU_Foster_Separator_801"


class DatahandlerInputStorageConfig(ResourceConfig):
    """Configuration for input data storage."""

    input_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["datahandler_input_storage"])
    sensor_id: str = "rofm-n01-0006"
    subfolder: str = "res"
    experiment_id: str = "LCU_Foster_Separator_801"


class OutputStorageConfig(ResourceConfig):
    """Configuration for output data storage."""

    output_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["output_storage"])
    sensor_id: str = "rofm-n01-0006"
    experiment_id: str = "LCU_Foster_Separator_801"


class OutputDeltaLakeStorageConfig(ResourceConfig):
    """Configuration for output data storage."""

    output_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["output_delta_lake_storage"])


class MpfloopReferenceStorageConfig(ResourceConfig):
    """Configuration for mpfloop reference data storage."""

    reference_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_storage"])


class ReferenceStorageConfig(ResourceConfig):
    """Configuration for reference data storage."""

    reference_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_storage"])
    account_name: str = ""
    field_id: str = "LCU_Foster_Separator_801"
    subfolder: str = "manual_export"


class ReferenceOutputStorageConfig(ResourceConfig):
    """Configuration for reference data storage."""

    reference_out_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["reference_output_storage"])
    field_id: str = "LCU_Foster"


class ExportStorageConfig(ResourceConfig):
    """Configuration for deployment data storage."""

    export_base_path: str = os.getenv(STORAGE_ENV_VAR_BY_KEY["export_model_storage"])


@resource(config_schema=SetJobConfigurationConfig.to_config_schema())
def set_configuration(context: InitResourceContext) -> bool:
    """Resource to provide the save_as_sensor_config flag."""
    config = SetJobConfigurationConfig.from_context(context)
    return config.save_as_sensor_config


@resource(config_schema=EmptyProcessedConfig.to_config_schema())
def empty_processed(context: InitResourceContext) -> bool:
    """Resource to provide the empty_processed flag."""
    config = EmptyProcessedConfig.from_context(context)
    return config.empty_processed


@resource(config_schema=ConfigurationStorageConfig.to_config_schema())
def configuration_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the configuration data path."""
    config = ConfigurationStorageConfig.from_context(context)
    data_path = get_joined_path(config.input_base_path, [Dirnames.sensor_configurations])
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=EmatInputStorageConfig.to_config_schema())
def emat_input_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the input data path."""
    config = EmatInputStorageConfig.from_context(context)
    data_path = get_joined_path(
        config.input_base_path,
        [config.sensor_id, config.subfolder, config.experiment_id]
        if config.subfolder
        else [config.sensor_id, config.experiment_id],
    )
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=DatahandlerInputStorageConfig.to_config_schema())
def datahandler_input_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the input data path."""
    config = DatahandlerInputStorageConfig.from_context(context)
    data_path = get_joined_path(
        config.input_base_path,
        [config.sensor_id, config.subfolder, config.experiment_id]
        if config.subfolder
        else [config.sensor_id, config.experiment_id],
    )
    storage = create_data_storage(data_path)
    return storage


# TODO (André): This is quite repetitive. Can we apply DRY principles here?


@resource(config_schema=OutputStorageConfig.to_config_schema())
def output_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the output data path."""
    config = OutputStorageConfig.from_context(context)
    data_path = get_joined_path(config.output_base_path, [config.sensor_id, config.experiment_id])
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=OutputDeltaLakeStorageConfig.to_config_schema())
def output_delta_lake_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the output delta lake data path."""
    config = OutputDeltaLakeStorageConfig.from_context(context)
    data_path = config.output_base_path
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ReferenceStorageConfig.to_config_schema())
def reference_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the reference data path."""
    config = ReferenceStorageConfig.from_context(context)
    data_path = get_joined_path(config.reference_base_path, [config.field_id, config.subfolder])
    storage = create_data_storage(data_path, account_name=config.account_name)
    return storage


@resource(config_schema=MpfloopReferenceStorageConfig.to_config_schema())
def mpfloop_storage(context: InitResourceContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the mpfloop reference data path."""
    config = MpfloopReferenceStorageConfig.from_context(context)
    data_path = get_joined_path(config.reference_base_path, [Dirnames.mpfloop_subdir])
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ReferenceOutputStorageConfig.to_config_schema())
def reference_output_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the reference output data path."""
    config = ReferenceOutputStorageConfig.from_context(context)
    data_path = get_joined_path(
        config.reference_out_base_path,
        [
            config.field_id,
        ],
    )
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=DatasetStorageConfig.to_config_schema())
def dataset_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the dataset data path."""
    config = DatasetStorageConfig.from_context(context)
    storage = create_data_storage(config.dataset_base_path)
    return storage


@resource(config_schema=CameraReferenceStorageConfig.to_config_schema())
def camera_storage(context: InitResourceContext) -> DataStorage:
    """Asset to create a data storage instance pointing to the camera reference data path."""
    config = CameraReferenceStorageConfig.from_context(context)
    data_path = get_joined_path(
        config.reference_base_path, [Dirnames.camera_subdir, config.experiment_id]
    )
    storage = create_data_storage(data_path)
    return storage


@resource(config_schema=ExportStorageConfig.to_config_schema())
def export_storage(context: InitResourceContext) -> DataStorage:
    """Resource to create a data storage instance pointing to the export data path."""
    config = ExportStorageConfig.from_context(context)
    storage = create_data_storage(config.export_base_path)
    return storage


# TODO (André): Split up in two resources yielding a client and a run
# Make sure we have a single run_id per job
class MlflowTrackingWithRunName(ConfigurableResource):
    """
    Resource for MLflow tracking with automatic run naming.

    This resource sets up MLflow tracking from the dagster-mlflow integration and
    automatically sets the run name based on the Dagster job name and run ID.
    """

    tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    artifact_location: str = os.getenv("MLFLOW_ARTIFACT_LOCATION", "./data/models")

    @contextmanager
    def yield_for_execution(self, context: InitResourceContext):
        """Context manager to yield the MLflow client with the run name set."""
        should_skip_run = [
            Jobnames.fingerprint_inference,
            Jobnames.autocalibration_inference,
            Jobnames.emlichheim_inference,
            Jobnames.fp_model_onnx_export,
        ]

        experiment_name = get_experiment_name(context.run.job_name)
        mlflow_config = {
            "tracking_uri": self.tracking_uri,
            "experiment_name": experiment_name,
        }
        inner_context = context.replace_config(mlflow_config)

        if context.run.job_name in should_skip_run:
            context.log.info(
                f"Providing MLflow client without starting run for job: {context.run.job_name}"
            )
            yield ConfiguredDagsterMlflow(inner_context)
        else:
            with contextmanager(mlflow_tracking.resource_fn)(inner_context) as mlflow_client:
                context.log.info("MLflow run started. Setting run name...")
                set_mlflow_run_name(
                    dagster_job_name=context.run.job_name,
                )
                context.log.info(f"MLflow run name set for experiment '{experiment_name}'.")
                yield mlflow_client
