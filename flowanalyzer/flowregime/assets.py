"""Assets for flow regime analysis."""

from common.ids.mpf_result_id import MpfResultId

from dagster import AssetExecutionContext, Output, asset
from flowanalyzer.automation.flowregime import flowfeature_sensor_partitions
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.flow.feature import read_feature_files_as_array
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.flowregime.configs import ModelConfig
from flowanalyzer.model.flowregime.flowfeaturemodel import FlowFeatureModel
from flowanalyzer.model.utils import (
    get_model_from_class,
)
from flowanalyzer.utils.filenames import Jobnames


@asset(
    required_resource_keys={"datahandler_input_storage", "output_storage", "set_configuration"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_datahandler_files(
    context: AssetExecutionContext,
    config: EmatSensorFilesConfig,
):
    """Asset to collect datahandler output files (intermediate and final results of datahandler
    algorithms executed on Head Unit) that should be used to for dataset generation."""

    if context.resources.set_configuration:
        datahandler_files = []
        metadata = {"sensor_config_run": "true"}
    else:
        storage: DataStorage = context.resources.datahandler_input_storage

        context.log.info(f"Looking for datahandler output files at {storage.base_path}.")
        # TODO: handle the case where only some files are not found in datahandler_input_storage
        # but others are present (file specific check)
        try:
            datahandler_files = collect_sensor_files(
                data_storage=storage,
                start_time=config.start_time,
                stop_time=config.stop_time,
                filter_str=config.filter_string,
                file_extension=config.file_extension,
                logger=context.log,
            )
        except FileNotFoundError:
            output_storage: DataStorage = context.resources.output_storage

            context.log.warning(
                f"Datahandler files not found in '{storage.base_path}'. "
                f"Searching for Datahandler files in output storage "
                f"'{output_storage.base_path}' instead."
            )

            datahandler_files = collect_sensor_files(
                sub_directory=Jobnames.datahandler_emulation,
                data_storage=output_storage,
                start_time=config.start_time,
                stop_time=config.stop_time,
                filter_str=config.filter_string,
                file_extension=config.file_extension,
                logger=context.log,
            )

        metadata = {
            "num_files": len(datahandler_files),
            "start_time": config.start_time,
            "stop_time": config.stop_time,
        }
        context.log.info(f"Registered {len(datahandler_files)} files in {storage.base_path}.")

    return Output(datahandler_files, metadata=metadata)


@asset(
    group_name="flowfeature",
    required_resource_keys={"set_configuration"},
    partitions_def=flowfeature_sensor_partitions,
)
def fr_direct_signals_loaded(
    context: AssetExecutionContext,
    fr_datahandler_files: list[EmatSensorDataFile],
):
    """Asset to extract direct signal magnitudes."""

    if not context.resources.set_configuration:
        result_id = MpfResultId.DS_AMPLITUDES

        ds_times, ds_amplitudes = read_feature_files_as_array(
            datahandler_files=fr_datahandler_files, result_id=result_id
        )

        return Output((ds_times, ds_amplitudes))


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> FlowFeatureModel | None:
    """Asset to load FlowFeatureModel."""

    if not context.resources.set_configuration:
        flowfeaturemodel = get_model_from_class(
            model_name=config.registered_model_name,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )

        if flowfeaturemodel is None:
            context.log.error(f"No module found for model {config.registered_model_name} ")

        return flowfeaturemodel
