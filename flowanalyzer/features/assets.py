"""Assets feature extraction from EMAT sensor data."""

from pathlib import Path

from config import MpfConfigType
from data_processing.data_handler.flow_eval_handlers.mpf_mux_data_handler_short_config import (
    MpfMuxDataHandlerShortConfig,
)
from datalogging_v2.hdf5_file_data_record import Hdf5FileDataRecord

from dagster import AssetExecutionContext, asset
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.config import DataHandlerConfig
from flowanalyzer.features.ops.data import read_state_data_from_hdf5
from flowanalyzer.features.ops.mpfconfig import fetch_mpf_config_from_api
from flowanalyzer.utils.filenames import Jobnames


@asset(
    required_resource_keys={"output_storage"},
    group_name="features",
)
def datahandler_features(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    config: DataHandlerConfig,
):
    """Asset to extract human generated features from sensor files."""

    data_handler = MpfMuxDataHandlerShortConfig()
    output_storage: DataStorage = context.resources.output_storage

    for idx, sensor_file in enumerate(sensor_files):
        state_data_list, configs = read_state_data_from_hdf5(sensor_file)

        if MpfConfigType.MpfAlgorithm not in configs:
            configs[MpfConfigType.MpfAlgorithm] = fetch_mpf_config_from_api(
                config_id=config.config_id, logger=context.log
            )
        data_handler.configure(configs)
        context.log.info(f"Processing file {idx + 1}/{len(sensor_files)}: {sensor_file.filepath}")

        filepath = Path(*[Jobnames.datahandler_emulation, sensor_file.filepath.parts[-1]])

        results_file = Hdf5FileDataRecord()

        with output_storage.open_write_stream(filepath) as buffer:
            results_file._open(path=buffer, mode="w-", cfgs=configs, h5_kwargs={})
            results_file._init_log_file_for_write(cfgs=configs)

            for state_data in state_data_list:
                try:
                    results_data = data_handler.handle_data(state_data)
                    for results in results_data:
                        results_file.add_result_data(results)
                except Exception as e:
                    context.log.warning(
                        f"Error processing state data {state_data} in "
                        f"file {sensor_file.filepath} with error: {e}"
                    )

            results_file.close()
