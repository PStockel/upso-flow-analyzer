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
from deltalake.exceptions import TableNotFoundError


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
    def _get_delta_full_path(self, path: str | Path) -> str | Path:
        """Returns the full path for Delta operations.

        Args:
            path (str | Path): The relative path to the Delta table.

        Returns:
            str | Path: The full path to use for Delta operations.
        """
        pass

    @abstractmethod
    def _get_delta_kwargs(self) -> dict:
        """Returns additional kwargs for Delta operations (e.g., storage options).

        Returns:
            dict: Dictionary of kwargs to pass to Delta operations.
        """
        pass

    def delta_table_exists(self, path: str | Path) -> bool:
        """Checks if a Delta table exists at the specified path.

        Args:
            path (str | Path): The path of the Delta table to check.
        Returns:
            bool: True if the Delta table exists, False otherwise.
        """
        full_path = self._get_delta_full_path(path)

        try:
            _ = pl.scan_delta(full_path, **self._get_delta_kwargs()).collect_schema()
            return True
        except (TableNotFoundError, FileNotFoundError):
            return False

    def read_delta(self, path: str | Path) -> pl.DataFrame:
        """Reads a Delta table from the specified path into a Polars DataFrame.

        Args:
            path (str | Path): The path of the Delta table to read.

        Returns:
            pl.DataFrame: The Polars DataFrame read from the Delta table.
        """
        full_path = self._get_delta_full_path(path)

        try:
            df = pl.read_delta(full_path, **self._get_delta_kwargs())
            return df
        except (TableNotFoundError, FileNotFoundError) as e:
            raise Exception(
                f"Error reading Delta table from path: {path} ({self.__class__.__name__}): {e}"
            ) from e

    def write_delta(
        self,
        path: str | Path,
        data: pl.DataFrame,
        logger: logging.Logger,
        delta_merge_options: dict[str, str] | None = None,
        allow_schema_evolution: bool = False,
        partition_cols: list[str] | None = None,
    ) -> None:
        """Writes a Polars DataFrame to a Delta table at the specified path.

        Args:
            path (str | Path): The path (relative to the data storage) where the
                Delta table will be written.
            data (pl.DataFrame): The Polars DataFrame to write.
            logger (logging.Logger): Logger for logging messages during the write operation.
            delta_merge_options (dict[str, str] | None, optional): Options for Delta merge
                operations. Defaults to None.
            allow_schema_evolution (bool, optional): If True, allows schema evolution during
                the write operation. Defaults to False.
            partition_cols (list[str] | None, optional): Columns to partition by. Defaults to None.
        """
        if allow_schema_evolution:
            if delta_merge_options is None:
                raise ValueError(
                    "delta_merge_options must be provided when allow_schema_evolution is True."
                )

            delta_merge_options = delta_merge_options | {"merge_schema": True}

        full_path = self._get_delta_full_path(path)
        delta_kwargs = self._get_delta_kwargs()

        table_exists = self.delta_table_exists(path)

        if not table_exists:
            try:
                # first time write
                logger.info(
                    f"Writing initial Delta table to path: {path} ({self.__class__.__name__})"
                )
                data.write_delta(
                    full_path,
                    delta_write_options={
                        "partition_by": partition_cols,
                    },
                    **delta_kwargs,
                )
            except Exception as e:
                raise Exception(
                    f"Error writing initial Delta table to path: {path} "
                    f"({self.__class__.__name__}): {e}"
                ) from e
        else:
            if delta_merge_options is None:
                raise ValueError(
                    "delta_merge_options must be provided when merging into an "
                    "existing Delta table."
                )

            try:
                logger.info(
                    f"Merging data into existing Delta table at path: {path} "
                    f"({self.__class__.__name__})"
                )

                (
                    data.write_delta(
                        full_path,
                        mode="merge",
                        delta_merge_options=delta_merge_options,
                        **delta_kwargs,
                    )
                    .when_matched_update_all()
                    .when_not_matched_insert_all()
                    .execute()
                )
            except Exception as e:
                raise Exception(
                    f"Error merging data into existing Delta table at path: {path} "
                    f"({self.__class__.__name__}): {e}"
                ) from e
