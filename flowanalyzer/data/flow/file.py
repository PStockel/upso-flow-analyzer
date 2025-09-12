"""Module for File representation for Raw Reference data."""

import logging
from pathlib import Path
from typing import Optional

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage


class RawReferenceDataFile(DataFile):
    """Class representing file infos for EMAT sensor data.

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
        filepath: str | Path,
        config_type: str,
        storage: DataStorage,
    ):
        """
        Initialize a RawReferenceDataFile instance.

        Args:
            filepath: path to the data file.
            config_type: Type of configuration used for the data.
            storage: DataStorage instance the file belongs to.
        """
        super().__init__(filepath=filepath, storage=storage)
        self.config_type = config_type


class UnknownStateError(Exception):
    """Custom exception for unknown state errors."""

    def __init__(self, state_cnt: int):
        """Initialize an UnknownStateError instance."""
        super().__init__(f"Unknow number of states: {state_cnt}.")
        self.state_cnt = state_cnt


def collect_raw_reference_files(
    data_storage: DataStorage,
    sub_directory: Optional[str | Path] = "",
    filter_str: Optional[str] = "",
    file_extension: str = ".hdf5",
    logger: Optional[logging.Logger] = None,
) -> list[RawReferenceDataFile]:
    """
    Collect sensor data files with the specified extension between start and stop time.

    Args:
        data_storage (DataStorage): Data storage instance to access files.
        start_time (str): Start time for filtering files.
        stop_time (str): Stop time for filtering files.
        sub_directory (str | Path): Optional subdirectory within the data storage to search for
            files.
        filter_str (str): Optional string to filter files by name.
        file_extension (str): The file extension to look for.
        logger (Logger): Logger for logging warnings.

    Returns:
        List[EmatSensorDataFile]: A list of sensor data files.
    """
    file_list = data_storage.ls(path=sub_directory, recursive=True)
    file_list = [file for file in file_list if file.endswith(file_extension)]

    if filter_str:
        file_list = [file for file in file_list if filter_str in file]

    if not file_list:
        if not logger:
            logger = logging.getLogger(__name__)
        error = FileNotFoundError(
            f"No sensor files found in {Path(*[data_storage.base_path, sub_directory])} with "
            f"extension {file_extension} and filter '{filter_str}'.",
        )
        logger.error(error)
        raise error
    else:
        sensor_file_list = []
        for file in file_list:
            sensor_file = RawReferenceDataFile(
                filepath=file, config_type=filter_str, storage=data_storage
            )

            sensor_file_list.append(sensor_file)

        if not sensor_file_list:
            if not logger:
                logger = logging.getLogger(__name__)
            error = FileNotFoundError(
                f"No sensor files found in {Path(*[data_storage.base_path, sub_directory])} "
                f"with extension {file_extension} and "
                f"filter '{filter_str}'.",
            )
            logger.error(error)
            raise error

        return sensor_file_list
