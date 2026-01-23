"""Module for File representation for EMAT sensor data."""

import datetime
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import h5py

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage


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
    dt_timestamp: datetime.datetime
    unix_timestamp: float

    def __init__(
        self,
        filepath: str | Path,
        storage: DataStorage,
        config_type: str,
    ):
        """
        Initialize an EmatSensorDataFile instance.

        Args:
            filepath: path to the data file.
            storage: DataStorage instance the file belongs to.
            config_type: Type of configuration used for the data.
        """
        super().__init__(filepath, storage)
        self.config_type = config_type
        date_str, time_str = self.filename.rsplit("_", 3)[-3:-1]
        self.dt_timestamp = datetime.datetime.strptime(
            f"{date_str}_{time_str}", "%Y%m%d_%H%M%S"
        ).replace(tzinfo=datetime.UTC)
        self.unix_timestamp = int(self.dt_timestamp.timestamp())

    @contextmanager
    def open_hdf5(self):
        """
        Open the HDF5 file for reading.
        """
        file_obj = self.get()
        if file_obj is None:
            raise FileNotFoundError(f"File not found: {self.filepath}")
        with h5py.File(file_obj, "r") as hdf5_file:
            yield hdf5_file

    def get_bscan_count(self) -> int:
        """
        Get the number of BScans in the EMAT sensor data file.

        Returns:
            int: Number of BScans in the file.
        """
        with self.open_hdf5() as hdf5_file:
            # for cleaned data
            if "data" in hdf5_file.keys():
                bscan_count = len(hdf5_file["data"])
            # for raw data
            elif "state_data" in hdf5_file.keys():
                bscan_count = len(list(hdf5_file["state_data"].keys()))
            else:
                raise KeyError(
                    "The HDF5 file does not contain 'data' (cleaned input) or 'state_data' "
                    "(raw input) group. Cannot determine BScan count."
                )
        return bscan_count

    def to_dict(self) -> dict:
        """Convert the EmatSensorDataFile instance to a dictionary."""
        class_dict = super().to_dict()
        return {
            **class_dict,
            "timestamp": self.unix_timestamp,
        }


class UnknownStateError(Exception):
    """Custom exception for unknown state errors."""

    def __init__(self, state_cnt: int):
        """Initialize an UnknownStateError instance."""
        super().__init__(f"Unknow number of states: {state_cnt}.")
        self.state_cnt = state_cnt


def collect_all_sensor_files(
    data_storage: DataStorage,
    sub_directory: str | Path = "",
    filter_str: str | None = None,
    file_extension: str = ".hdf5",
    logger: logging.Logger | None = None,
) -> list[EmatSensorDataFile]:
    """
    Collect data files with the specified extension between start and stop time.

    Args:
        data_storage (DataStorage): Data storage instance to search for files.
        sub_directory (str | Path): Optional subdirectory within the data storage to search for
            files.
        filter_str (str): Optional string to filter files by name.
        file_extension (str): The file extension to look for.
        logger (Logger): Logger for logging warnings.

    Returns:
        List[DataFile]: A list of sensor data files.
    """
    function_start = time.time()

    if not logger:
        logger = logging.getLogger(__name__)

    logger.info("[TIMING] Starting collect_all_sensor_files")

    ls_start = time.time()
    file_list = data_storage.ls(path=sub_directory, recursive=True)
    ls_elapsed = time.time() - ls_start
    logger.info(
        f"[TIMING] Storage listing completed: {ls_elapsed:.3f}s ({len(file_list)} files found)"
    )

    filter_start = time.time()
    file_list = [file for file in file_list if file.endswith(file_extension)]

    if filter_str:
        file_list = [file for file in file_list if filter_str in file]
    filter_elapsed = time.time() - filter_start
    logger.info(
        f"[TIMING] File filtering completed: {filter_elapsed:.3f}s "
        f"({len(file_list)} files after filtering)"
    )

    if not file_list:
        error = FileNotFoundError(
            f"No files found in {Path(*[data_storage.base_path, sub_directory])!s} with "
            f"extension '{file_extension}' and filter '{filter_str}'."
        )
        logger.warning(error)
        raise error

    create_objects_start = time.time()
    collected_files = [
        EmatSensorDataFile(filepath=file, storage=data_storage, config_type=filter_str)
        for file in file_list
    ]
    create_objects_elapsed = time.time() - create_objects_start
    logger.info(
        f"[TIMING] File object creation: {create_objects_elapsed:.3f}s "
        f"({len(collected_files)} file objects created)"
    )

    function_elapsed = time.time() - function_start
    logger.info(
        f"[TIMING] collect_all_sensor_files total: {function_elapsed:.3f}s "
        f"({len(collected_files)} files collected)"
    )

    return collected_files


def collect_sensor_files(  # noqa: PLR0913
    data_storage: DataStorage,
    start_time: str,
    stop_time: str,
    sub_directory: str | Path = "",
    filter_str: str = "",
    file_extension: str = ".hdf5",
    logger: logging.Logger | None = None,
) -> list[EmatSensorDataFile]:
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
    function_start = time.time()

    if not logger:
        logger = logging.getLogger(__name__)

    logger.info("[TIMING] Starting collect_sensor_files")

    start_time = datetime.datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    start_time = start_time.replace(tzinfo=datetime.UTC)

    stop_time = datetime.datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    stop_time = stop_time.replace(tzinfo=datetime.UTC)

    ls_start = time.time()
    file_list = data_storage.ls(path=sub_directory, recursive=True, logger=logger)
    ls_elapsed = time.time() - ls_start
    logger.info(
        f"[TIMING] Storage listing completed: {ls_elapsed:.3f}s ({len(file_list)} files found)"
    )

    filter_start = time.time()
    file_list = [file for file in file_list if file.endswith(file_extension)]

    if filter_str:
        file_list = [file for file in file_list if filter_str in file]
    filter_elapsed = time.time() - filter_start
    logger.info(
        f"[TIMING] File filtering completed: {filter_elapsed:.3f}s "
        f"({len(file_list)} files after filtering)"
    )

    if not file_list:
        error = FileNotFoundError(
            f"No sensor files found in {Path(*[data_storage.base_path, sub_directory])} with "
            f"extension {file_extension} and filter '{filter_str}'."
        )
        logger.error(error)
        raise error
    else:
        create_objects_start = time.time()
        sensor_file_list = []
        for file in file_list:
            sensor_file = EmatSensorDataFile(
                filepath=file, storage=data_storage, config_type=filter_str
            )

            if start_time.timestamp() <= sensor_file.unix_timestamp < stop_time.timestamp():
                sensor_file_list.append(sensor_file)
        create_objects_elapsed = time.time() - create_objects_start
        logger.info(
            f"[TIMING] File object creation and time filtering: {create_objects_elapsed:.3f}s "
            f"({len(sensor_file_list)} files in time range)"
        )

        if not sensor_file_list:
            error = FileNotFoundError(
                f"No sensor files found in {Path(*[data_storage.base_path, sub_directory])} "
                f"between {start_time} and {stop_time} with extension {file_extension} and "
                f"filter '{filter_str}'."
            )
            logger.error(error)
            raise error

        sort_start = time.time()
        sensor_file_list = sorted(sensor_file_list, key=lambda file: file.unix_timestamp)
        sort_elapsed = time.time() - sort_start
        logger.info(f"[TIMING] File sorting completed: {sort_elapsed:.3f}s")

        function_elapsed = time.time() - function_start
        logger.info(
            f"[TIMING] collect_sensor_files total: {function_elapsed:.3f}s "
            f"({len(sensor_file_list)} files collected)"
        )

        return sensor_file_list
