"""
Defines the abstract base class for interacting with different data storage systems.

This base class outlines the common operations for file and directory management,
providing a consistent interface across various storage solutions like local file
systems and cloud-based object storage.
"""

import io
import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO

import polars as pl


class DataStorage(ABC):
    """
    Abstract base class for data storage operations.
    """

    base_path: str | Path

    @abstractmethod
    def exists(self, path: str | Path) -> bool:
        """Checks if a file or directory exists at the given path.

        Args:
            path (str | Path): The path to check.

        Returns:
            bool: True if the path exists, False otherwise.
        """
        pass

    @abstractmethod
    def is_file(self, path: str | Path) -> bool:
        """Checks if the path points to a file.

        Args:
            path (str | Path): The path to check.

        Returns:
            bool: True if the path is a file, False otherwise.
        """
        pass

    @abstractmethod
    def is_dir(self, path: str | Path) -> bool:
        """Checks if the path points to a directory.

        Args:
            path (str | Path): The path to check.

        Returns:
            bool: True if the path is a directory, False otherwise.
        """
        pass

    @abstractmethod
    def get(self, path: str | Path) -> BinaryIO:
        """Returns a file-like object for reading in binary mode.

        Args:
            path (str | Path): The path of the file to read.

        Returns:
            BinaryIO: A file-like object opened in binary read mode.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        pass

    @abstractmethod
    def put(self, path: str | Path, data: BinaryIO | bytes):
        """Saves data to the specified path.

        Args:
            path (str | Path): The path where the data should be saved.
            data (BinaryIO | bytes): The data to be saved, either as a
                file-like object (in binary read mode) or as bytes.
        """
        pass

    @abstractmethod
    def delete(self, path: str | Path, recursive: bool = False):
        """Deletes a file or directory at the given path.

        Args:
            path (str | Path): The path to the file or directory to delete.
            recursive (bool, optional): If True and the path is a directory,
                all contents will be recursively deleted. Defaults to False.

        Raises:
            FileNotFoundError: If the file or directory does not exist.
            OSError: If the directory is not empty and recursive is False.
        """
        pass

    @abstractmethod
    def ls(
        self, path: str | Path = "", recursive: bool = False, logger: logging.Logger | None = None
    ) -> list[str]:
        """Lists the content of a directory.

        Args:
            path (str | Path, optional): The path of the directory to list.
                Defaults to the root of the storage.
            recursive (bool, optional): If True, lists all files and subdirectories recursively.
                If False, lists only immediate children (files and subdirectories).
            logger (logging.Logger, optional): The logger to use. Defaults to None.

        Returns:
            list[str]: A list of names (files and subdirectories) within the directory.

        Raises:
            NotADirectoryError: If the given path is not a directory.
        """
        pass

    @abstractmethod
    def mkdir(self, path: str | Path, parents: bool = True, exist_ok: bool = True):
        """Creates a new directory at the given path.

        Args:
            path (str | Path): The path of the directory to create.
            parents (bool, optional): If True, any missing parent directories
                will be created. Defaults to True.
            exist_ok (bool, optional): If True, no error will be raised if the
                target directory already exists. Defaults to True.

        Raises:
            OSError: If the directory cannot be created (e.g., due to permissions).
        """
        pass

    @abstractmethod
    def get_metadata(self, path: str | Path) -> dict[str, str]:
        """Retrieves metadata for a file or directory.

        Args:
            path (str | Path): The path to the file or directory.

        Returns:
            dict[str, str]: A dictionary containing the metadata.
        """
        pass

    @abstractmethod
    def set_metadata(self, path: str | Path, metadata: dict[str, str]):
        """Sets metadata for a file or directory.

        Args:
            path (str | Path): The path to the file or directory.
            metadata (dict[str, str]): A dictionary containing the metadata to set.
        """
        pass

    @abstractmethod
    def move(
        self,
        source_path: str | Path,
        destination_path: str | Path,
        destination_storage: "DataStorage" = None,
    ):
        """Moves a file or directory from the source path to the destination path.

        Args:
            source_path (str | Path): The path of the item to move.
            destination_path (str | Path): The destination path for the item.
            destination_storage ('DataStorage', optional): If provided and is a
                different DataStorage instance, the move operation will occur
                between the two storage systems. Defaults to None (move within
                the same storage).
        """
        pass

    @abstractmethod
    def _resolve_path(self, path: str | Path) -> str | Path:
        """Resolves a given path relative to the base path.

        Args:
            path (str | Path): The path which should be resolved
                in the context of the used DataStorage.

        Returns:
            str | Path: Path resolved to be useable by the DataStorage
        """
        pass

    @contextmanager
    def open_write_stream(self, path: str | Path):
        """Open a write stream to a file which can be used within a context manager."""
        path = self._resolve_path(path)
        with io.BytesIO() as buffer:
            yield buffer
            buffer.seek(0)
            self.put(path, buffer)

    def read_parquet(self, path: str | Path) -> pl.DataFrame:
        """Reads a Parquet file from the specified path into a Polars DataFrame.

        Args:
            path (str | Path): The path of the Parquet file to read.
        Returns:
            pl.DataFrame: The Polars DataFrame read from the Parquet file.
        """
        with self.get(path) as read_stream:
            return pl.read_parquet(read_stream)

    def write_parquet(self, path: str | Path, data: pl.DataFrame) -> None:
        """Writes a Polars DataFrame to a Parquet file at the specified path.

        Args:
            path (str | Path): The path (relative to the data storage) where the
                Parquet file will be written.

            data (pl.DataFrame): The Polars DataFrame to write.
        """
        with self.open_write_stream(path) as write_stream:
            data.write_parquet(write_stream)

    @abstractmethod
    def read_delta(self, path: str | Path) -> pl.DataFrame:
        """Reads a Delta table from the specified path into a Polars DataFrame.

        Args:
            path (str | Path): The path of the Delta table to read.

        Returns:
            pl.DataFrame: The Polars DataFrame read from the Delta table.
        """
        raise NotImplementedError(
            "Delta Lake reading not implemented for the current data storage backend."
        )

    @abstractmethod
    def write_delta(
        self,
        path: str | Path,
        data: pl.DataFrame,
        delta_merge_options: dict[str, str] | None = None,
        allow_schema_evolution: bool = False,
        partition_cols: list[str] | None = None,
    ) -> None:
        """Writes a Polars DataFrame to a Delta table at the specified path.

        Args:
            path (str | Path): The path (relative to the data storage) where the
                Delta table will be written.
            data (pl.DataFrame): The Polars DataFrame to write.
            delta_merge_options (dict[str, str], optional): Additional options for delta merge.
                Defaults to {}.
            allow_schema_evolution (bool, optional): If True, allows schema evolution
                during the write operation. Defaults to False.
            partition_cols (list[str], optional): List of columns to partition the Delta table by.
                Defaults to None.

        Returns:
            None
        """
        raise NotImplementedError(
            "Delta Lake writing not implemented for the current data storage backend."
        )
