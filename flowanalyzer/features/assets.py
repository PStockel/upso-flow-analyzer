"""Assets feature extraction from EMAT sensor data."""

from pathlib import Path

from config import MpfConfigType
from dagster import AssetExecutionContext, asset
from data_processing.data_handler.flow_eval_handlers.mpf_mux_data_handler_short_config import (
    MpfMuxDataHandlerShortConfig,
)
from datalogging_v2.hdf5_file_data_record import Hdf5FileDataRecord

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.data import read_state_data_from_hdf5
from flowanalyzer.utils.filenames import Jobnames


@asset(
    required_resource_keys={"output_storage"},
    group_name="features",
)
def datahandler_features(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
):
    """Asset to extract human generated features from sensor files."""

    data_handler = MpfMuxDataHandlerShortConfig()
    output_storage: DataStorage = context.resources.output_storage

    for idx, sensor_file in enumerate(sensor_files):
        state_data_list, configs = read_state_data_from_hdf5(sensor_file)

        context.log.info(f"Processing file {idx + 1}/{len(sensor_files)}: {sensor_file.filepath}")
        configs[MpfConfigType.MpfAlgorithm] = data_handler._parameter

        filepath = Path(*[Jobnames.datahandler_emulation, sensor_file.filepath.parts[-1]])

        results_file = Hdf5FileDataRecord()

        with output_storage.open_write_stream(filepath) as buffer:
            results_file._open(path=buffer, mode="w-", cfgs=configs, h5_kwargs={})
            results_file._init_log_file_for_write(cfgs=configs)

            for state_data in state_data_list:
                results_data = data_handler.handle_data(state_data)
                for results in results_data:
                    results_file.add_result_data(results)

            results_file.close()
