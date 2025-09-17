"""Module for File representation for Raw Reference data."""

import logging
from datetime import datetime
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
    # start_time: Optional[str] = None,
    # stop_time: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> list[RawReferenceDataFile]:
    """
    Collect raw reference data files with the specified extension between start and stop time.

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
        List[RawReferenceDataFile]: A list of raw reference data files.
    """
    file_list = data_storage.ls(path=sub_directory, recursive=True)
    file_list = [file for file in file_list if file.endswith(file_extension)]

    if filter_str:
        file_list = [file for file in file_list if filter_str in file]

    # start_datetime = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    # stop_datetime = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    # logger.info(
    #     f"Filtering reference files between {start_datetime} and "
    #     f"{stop_datetime}. Temporarily disabled."
    # )
    # file_list = filter_files_by_time(file_list, start=start_datetime, stop=stop_datetime)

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


def filter_files_by_time(
    filenames: list[str],
    start: Optional[datetime] = None,
    stop: Optional[datetime] = None,
) -> list[str]:
    """
    Keep only files that overlap with [start, stop].
    Either start or stop may be None (open-ended).
    """
    results = []
    for fname in filenames:
        parsed = _parse_file_time(fname)
        if not parsed:
            continue
        file_start, file_end = parsed

        if start and file_end < start:
            continue  # file ends before window
        if stop and file_start > stop:
            continue  # file starts after window

        results.append(fname)
    return results


def _parse_file_time(filename: str) -> tuple[datetime, datetime] | None:
    """
    Extract timestamp from filename.
    Q: Example file name like "FosterCTB_2025-08-22-25T0000-2025-08-23T1111.csv"?
    """
    # TODO: need to clarify how the timestamp is represented in the filename
    # Currently the timestamp in the filename doesn't match the actual data time range

    pass
