"""Module for File representation for EMAT sensor data."""

import glob
import os
from datetime import datetime, timezone
from logging import Logger, getLogger
from typing import Optional

from flowanalyzer.data.file import DataFile


class EmatSensorDataFile(DataFile):
    """Class representing a file infos for EMAT sensor data.

    Attributes:
        filepath (str): Path to the data file.
        filename (str): Name of the data file.
        dt_timestamp (datetime): Timestamp of the data file as a datetime object (original).
        unix_timestamp (float): Timestamp of the data file as a Unix timestamp.
        config_type (str): Type of configuration used for the data.
    """

    config_type: str

    def __init__(
        self,
        filepath: str,
        config_type: str,
    ):
        """
        Initialize an EmatSensorDataFile instance.

        Args:
            filepath: path to the data file.
        """
        super().__init__(filepath)
        self.config_type = config_type


class UnknownStateError(Exception):
    """Custom exception for unknown state errors."""

    def __init__(self, state_cnt: int):
        """Initialize an UnknownStateError instance."""
        super().__init__(f"Unknow number of states: {state_cnt}.")
        self.state_cnt = state_cnt


def collect_sensor_files(  # noqa: PLR0913
    data_path: str,
    start_time: str,
    stop_time: str,
    filter_str: Optional[str] = None,
    file_extension: str = "*.hdf5",
    config_type: str = "short_config",
    logger: Optional[Logger] = None,
) -> list[EmatSensorDataFile]:
    """
    Collect sensor data files with the specified extension between start and stop time.

    Args:
        data_path (str): Path to the directory containing sensor data files.
        start_time (str): Start time for filtering files.
        stop_time (str): Stop time for filtering files.
        filter_str (str): Optional string to filter files by name.
        file_extension (str): The file extension to look for.
        config_type (str): Type of configuration used for the data.
        logger (Logger): Logger for logging warnings.

    Returns:
        List[EmatSensorDataFile]: A list of sensor data files.
    """

    start_time = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    start_time = start_time.replace(tzinfo=timezone.utc)

    stop_time = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    stop_time = stop_time.replace(tzinfo=timezone.utc)

    file_list = glob.glob(
        os.path.join(data_path, "**", file_extension),
        recursive=True,
    )
    if filter_str:
        file_list = [file for file in file_list if filter_str in file]

    if not file_list:
        if not logger:
            logger = getLogger(__name__)
        logger.warning(
            f"No sensor files found in {data_path} " + f"with extension {file_extension}"
        )
        return []
    else:
        sensor_file_list = []
        for file in file_list:
            sensor_file = EmatSensorDataFile(filepath=file, config_type=config_type)

            if start_time.timestamp() <= sensor_file.unix_timestamp < stop_time.timestamp():
                sensor_file_list.append(sensor_file)

        if not sensor_file_list:
            if not logger:
                logger = getLogger(__name__)
            logger.warning(
                f"No sensor files found in {data_path} "
                f"between {start_time} and {stop_time} with extension {file_extension}"
            )
            return []

        sensor_file_list = sorted(sensor_file_list, key=lambda file: file.unix_timestamp)

        return sensor_file_list
