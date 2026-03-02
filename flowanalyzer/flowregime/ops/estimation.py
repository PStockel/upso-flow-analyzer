"""Ops for flow regime estimation."""

from common.data_types import ResultData
from common.ids.mpf_result_id import MpfResultId

from dagster import OpExecutionContext, op
from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.data import read_feature_from_results_hdf5
from flowanalyzer.utils.filenames import Jobnames


@op(required_resource_keys={"datahandler_input_storage", "output_storage", "set_configuration"})
def collect_datahandler_files_op(
    context: OpExecutionContext,
    config: EmatSensorFilesConfig,
) -> list[EmatSensorDataFile]:
    """Collect datahandler output files for flow regime estimation.

    Searches for datahandler result files in primary storage first. If not found,
    falls back to output storage under the datahandler_emulation job subdirectory.

    Args:
        context: Dagster op execution context providing resources and logging.
        config: Configuration specifying time range and file filters.

    Returns:
        List of datahandler result files found in storage.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping datahandler file collection (configuration mode)")
        return []

    storage: DataStorage = context.resources.datahandler_input_storage
    context.log.info(f"Looking for datahandler output files at {storage.base_path}.")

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
            f"Searching in output storage '{output_storage.base_path}' instead."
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

    context.log.info(f"Collected {len(datahandler_files)} datahandler files.")
    return datahandler_files


@op(required_resource_keys={"set_configuration"})
def extract_direct_signal_magnitudes_op(
    context: OpExecutionContext,
    datahandler_files: list[EmatSensorDataFile],
) -> list | None:
    """Extract direct signal magnitudes from datahandler files.

    Args:
        context: Dagster op execution context providing logging.
        datahandler_files: List of datahandler result files to process.

    Returns:
        List of direct signal magnitude arrays, or None in configuration mode.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping signal magnitude extraction (configuration mode)")
        return None

    if not datahandler_files:
        context.log.warning("No datahandler files provided - returning empty list.")
        return []

    direct_signal_id = MpfResultId.DS_AMPLITUDES
    direct_signals: list = []

    for file in datahandler_files:
        direct_signal_results: list[ResultData] = read_feature_from_results_hdf5(
            result_file=file, feature_id=direct_signal_id
        )

        for ds_result in direct_signal_results:
            direct_signals.append(ds_result.results[direct_signal_id])

    context.log.info(f"Extracted {len(direct_signals)} direct signal magnitude entries.")
    return direct_signals
