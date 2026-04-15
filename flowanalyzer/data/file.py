"""Module for general file representation."""

import datetime
import logging
from pathlib import Path
from typing import BinaryIO

from flowanalyzer.datastorage.datastoragebase import DataStorage


class DataFile:
    """Class representing file infos.

    Attributes:
        filepath (Path): Path to the data file.
        filename (str): Name of the data file.
        storage (DataStorage): Data storage instance the file belongs to.
    """

    filepath: Path
    filename: str
    storage: DataStorage

    dt_timestamp: datetime.datetime | None = None
    unix_timestamp: float | None = None

    def __init__(self, filepath: str | Path, storage: DataStorage):
        """
        Initialize a DataFile instance.

        Args:
            filepath: path to the data file.
        """
        self.filepath = Path(filepath) if not isinstance(filepath, Path) else filepath
        self.filename = Path(filepath).name
        self.storage = storage

    @property
    def parent(self) -> Path:
        """Returns the parent directory of the file."""
        return self.filepath.parent

    @property
    def name(self) -> str:
        """Returns the name of the file.

        Returns:
            str: Name of the file.
        """
        return self.filepath.name

    def get_unix_timestamp(self) -> float:
        """
        Returns the timestamp of the file as a datetime object.
        """
        date_str, time_str = self.filename.rsplit("_", 3)[-3:-1]
        dt_timestamp = datetime.datetime.strptime(
            f"{date_str}_{time_str}", "%Y%m%d_%H%M%S"
        ).replace(tzinfo=datetime.UTC)
        return int(dt_timestamp.timestamp())

    def get(self) -> BinaryIO:
        """
        Returns the file object associated with the data file.

        Returns:
            BinaryIO | None: The file object or None if not found.

        Raises:
            FileNotFoundError: If the file is not found.
        """
        return self.storage.get(self.filepath)

    def get_metadata(self) -> dict | None:
        """
        Returns the metadata associated with the data file.

        Returns:
            dict | None: The metadata dictionary or None if not found.

        Raises:
            FileNotFoundError: If the file is not found.
        """
        return self.storage.get_metadata(self.filepath)

    def to_dict(self) -> dict:
        """Convert the DataFile instance to a dictionary."""
        # typing to string is necessary for mlflow logging functionality
        return {
            "filepath": str(self.filepath),
            "filename": str(self.filename),
            "storage_base_path": str(self.storage.base_path),
        }


def collect_files(
    data_storage: DataStorage,
    sub_directory: str | Path = "",
    filter_str: str | None = None,
    file_extension: str = ".hdf5",
    logger: logging.Logger | None = None,
) -> list[DataFile]:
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

    collected_files = [DataFile(filepath=file, storage=data_storage) for file in file_list]

    return collected_files
