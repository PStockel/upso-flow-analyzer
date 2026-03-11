"""Ops for datahandler feature extraction from EMAT sensor data."""

from pathlib import Path

from config import MpfConfigType
from data_processing.data_handler.flow_eval_handlers.mpf_mux_data_handler_short_config import (
    MpfMuxDataHandlerShortConfig,
)
from datalogging_v2.hdf5_file_data_record import Hdf5FileDataRecord

from dagster import OpExecutionContext, op
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.config import DataHandlerConfig
from flowanalyzer.features.core.data import read_state_data_from_hdf5
from flowanalyzer.features.core.mpfconfig import fetch_mpf_config_from_api
from flowanalyzer.utils.filenames import Jobnames


@op(required_resource_keys={"output_storage", "set_configuration"})
def extract_datahandler_features_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    config: DataHandlerConfig,
) -> None:
    """Extract features from sensor files using hu-apps datahandler emulation.

    This op processes EMAT sensor files through the MpfMuxDataHandlerShortConfig
    to extract human-generated features. It writes results to HDF5 files in the
    output storage location.

    When in configuration mode (set_configuration=True), this op skips processing
    to allow sensor configuration to be saved without processing data.

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to process.
        config: Configuration specifying the MPF config ID for feature extraction.

    Note:
        If the MPF algorithm configuration is not found in the sensor file,
        it will be fetched from the remote API using Azure AD authentication.
    """
    if context.resources.set_configuration:
        context.log.info("Skipping feature extraction (configuration mode)")
        return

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
