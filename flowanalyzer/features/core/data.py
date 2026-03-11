"""Module containing function for processing state data with hu-apps methods."""

from common.data_types import ResultData, StateDataBase
from common.ids.mpf_result_id import MpfResultId
from datalogging_v2 import Hdf5FileDataRecord

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.file import EmatSensorDataFile


def read_state_data_from_hdf5(
    sensor_file: EmatSensorDataFile,
) -> tuple[list[StateDataBase], dict]:
    """Read state data and sensor configuration from the given EmatSensorDataFile
    Args:
        sensor_file: EmatSensorDataFile instance to read from.

    Returns:
        List of StateDataRaw objects (one per superloop)
        Dictionary of configurations used during data logging.
    """

    with sensor_file.get() as buffer:
        with Hdf5FileDataRecord.reader(buffer, allow_unsafe_config_reads=True) as data_log:
            state_data_list = []
            config = data_log.config
            for state_data in data_log.iter_state_data():
                state_data_list.append(state_data)

    return state_data_list, config


def read_result_data_from_hdf5(
    result_file: DataFile,
) -> list[ResultData]:
    """Read result data (intermediate data) from the given DataFile.
    Args:
        sensor_file: EmatSensorDataFile instance to read from.

    Returns:
        List of ResultData objects (one per superloop)
    """

    with result_file.get() as h5file:
        with Hdf5FileDataRecord.reader(h5file, allow_unsafe_config_reads=True) as data_log:
            result_data_list = []
            for result_data in data_log.iter_result_data():
                result_data_list.append(result_data)

    return result_data_list


def read_result_data_feature_from_hdf5(
    result_file: DataFile,
    feature_id: MpfResultId,
) -> list[ResultData]:
    """
    Read a specific intermediate results from the given EmatSensorDataFile.

    Args:
        result_file: DataFile instance to read from.
        feature_id: MpfResultId of the feature to read.

    Returns:
        List of ResultData objects (one per superloop)
    """

    with result_file.get() as buffer:
        with Hdf5FileDataRecord.reader(buffer, allow_unsafe_config_reads=True) as data_log:
            result_data_list = []  # will collect the signals, one list entr for each superloop:

            for result_data in data_log.iter_result_data(result_id=feature_id):
                result_data_list.append(result_data)

    return result_data_list
