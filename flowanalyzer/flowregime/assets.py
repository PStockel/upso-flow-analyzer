"""Assets for flow regime analysis."""

from common.data_types import ResultData
from common.ids.mpf_result_id import MpfResultId

from dagster import AssetExecutionContext, Output, asset
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.data import read_feature_from_results_hdf5
from flowanalyzer.utils.filenames import Jobnames


@asset(
    required_resource_keys={"datahandler_input_storage", "output_storage", "set_configuration"},
    group_name="flowregime",
)
def datahandler_files(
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
    group_name="flowregime",
)
def direct_signal_magnitudes(
    context: AssetExecutionContext,
    datahandler_files: list[EmatSensorDataFile],
):
    """Asset to extract direct signal magnitudes."""

    direct_signal_id = MpfResultId.DS_AMPLITUDES

    direct_signals = []
    for file in datahandler_files:
        direct_signal_results: list[ResultData] = read_feature_from_results_hdf5(
            result_file=file, feature_id=direct_signal_id
        )

        for ds_result in direct_signal_results:
            direct_signals.append(ds_result.results[direct_signal_id])

    context.log.info(f"Extracted {len(direct_signals)} direct signal magnitude entries.")
