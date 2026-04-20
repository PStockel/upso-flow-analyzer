"""Module for handling collecting process data files."""

import datetime
import logging
from pathlib import Path

import polars as pl

from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.core.aligntime import detect_datetime_formats_from_series


def collect_process_data_files(  # noqa C901 PLR0912
    data_storage: DataStorage,
    start_time: str | None = None,
    stop_time: str | None = None,
    sub_directory: str | Path = "",
    filter_str: str | None = None,
    file_extension: str = ".parquet",
    time_format: str = "%Y_%m_%d_%H_%M_%S",
    logger: logging.Logger | None = None,
) -> list[DataFile]:
    """
    Collect process data files with the specified extension between start and stop time.

    Args:
        data_storage (DataStorage): Data storage instance to search for files.
        start_time (str | None): Start time for filtering files. If None, no filtering on start time
            is applied. Format: "%Y-%m-%d %H:%M:%S"
        stop_time (str | None): Stop time for filtering files. If None, no filtering on stop time
            is applied. Format: "%Y-%m-%d %H:%M:%S"
        sub_directory (str | Path): Optional subdirectory within the data storage to search for
            files.
        filter_str (str | None ): Optional string to filter files by name.
        time_format (str): The format of the timestamp in the filename for filtering files based
            on time.
        file_extension (str): The file extension to look for.
        logger (Logger): Logger for logging warnings.

    Returns:
        List[DataFile]: A list of data files matching the criteria.
    """

    if not logger:
        logger = logging.getLogger(__name__)

    if start_time:
        start_time = datetime.datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
        start_time = start_time.replace(tzinfo=datetime.UTC)
    if stop_time:
        stop_time = datetime.datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
        stop_time = stop_time.replace(tzinfo=datetime.UTC)

    file_list = data_storage.ls(path=sub_directory, recursive=True)

    file_list = [file for file in file_list if file.endswith(file_extension)]

    if filter_str:
        file_list = [file for file in file_list if filter_str in file]

    if not file_list:
        if not logger:
            logger = logging.getLogger(__name__)
        error = FileNotFoundError(
            f"No files found in {Path(*[data_storage.base_path, sub_directory])!s} with "
            f"extension '{file_extension}' and filter '{filter_str}'."
        )
        logger.warning(error)
        raise error
    else:
        if not time_format:
            try:
                time_format = detect_datetime_formats_from_series(
                    pl.Series([file.split("_", 1)[-1].split(".", 1)[0] for file in file_list])
                )
                if logger:
                    logger.info(
                        f"Detected time format '{time_format}' for process data files. "
                        f"Using this format to filter files by time."
                    )
            except ValueError:
                if logger:
                    logger.warning(
                        "Could not detect time format for process data files. "
                        "No time-based filtering will be applied."
                    )

        process_data_file_list = []
        for file in file_list:
            if time_format:
                process_data_file = DataFile(filepath=file, storage=data_storage)
                len_format = len(time_format.split("_"))
                datetime_str = ("_").join(
                    process_data_file.filename.split(".")[0].split("_")[-(len_format):]
                )
                dt_timestamp = datetime.datetime.strptime(datetime_str, time_format).replace(
                    tzinfo=datetime.UTC
                )
                unix_timestamp = int(dt_timestamp.timestamp())
                process_data_file.dt_timestamp = dt_timestamp
                process_data_file.unix_timestamp = unix_timestamp
                process_data_file_list.append(process_data_file)
            else:
                process_data_file_list.append(DataFile(filepath=file, storage=data_storage))

        if time_format and start_time and stop_time:
            process_data_file_list = [
                file
                for file in process_data_file_list
                if start_time.timestamp() <= file.unix_timestamp < stop_time.timestamp()
            ]

    return process_data_file_list
