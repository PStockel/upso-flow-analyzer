"""
Implements the DataStorage interface for interacting with the local file system.

Uses the pathlib library for path manipulation and provides methods for common
file and directory operations on the local filesystem.
"""

import logging
import shutil
from pathlib import Path
from typing import BinaryIO

import polars as pl

from flowanalyzer.datastorage.datastoragebase import DataStorage


class LocalDataStorage(DataStorage):
    """
    Implementation of the DataStorage interface for the local file system.
    """

    def __init__(self, base_path: str | Path = "."):
        """
        Initializes the LocalDataStorage with an optional base path.

        Args:
            base_path (str | Path, optional): The base directory for all relative
                path operations. Defaults to the current working directory.
        """
        self.base_path = Path(base_path).resolve()
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, path: str | Path) -> Path:
        """Resolves a given path relative to the base path.

        Args:
            path (str | Path): The path to resolve.

        Returns:
            pathlib.Path: The absolute path.
        """
        return self.base_path / Path(path)

    def exists(self, path: str | Path) -> bool:
        """Checks if a file or directory exists at the given path.

        Args:
            path (str | Path): The path to check.

        Returns:
            bool: True if the path exists, False otherwise.
        """
        return self._resolve_path(path).exists()

    def is_file(self, path: str | Path) -> bool:
        """Checks if the path points to a file.

        Args:
            path (str | Path): The path to check.

        Returns:
            bool: True if the path is a file, False otherwise.
        """
        return self._resolve_path(path).is_file()

    def is_dir(self, path: str | Path) -> bool:
        """Checks if the path points to a directory.

        Args:
            path (str | Path): The path to check.

        Returns:
            bool: True if the path is a directory, False otherwise.
        """
        return self._resolve_path(path).is_dir()

    def get(self, path: str | Path) -> BinaryIO:
        """Returns a file-like object for reading in binary mode.

        Args:
            path (str | Path): The path of the file to read.

        Returns:
            BinaryIO: A file-like object opened in binary read mode.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        try:
            return open(self._resolve_path(path), "rb")
        except FileNotFoundError as e:
            raise FileNotFoundError(f"File not found: {path} (local)") from e

    def put(self, path: str | Path, data: BinaryIO | bytes):
        """Saves data to the specified path. Creates parent directories if necessary.

        Args:
            path (str | Path): The path where the data should be saved.
            data (BinaryIO | bytes): The data to be saved, either as a
                file-like object (in binary read mode) or as bytes.
        """
        full_path = self._resolve_path(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            with open(full_path, "wb") as f:
                f.write(data)
        else:
            with open(full_path, "wb") as f:
                while chunk := data.read(4096):
                    f.write(chunk)

    def delete(self, path: str | Path, recursive: bool = False):
        """Deletes a file or directory. For directories, recursive deletion can be enabled.

        Args:
            path (str | Path): The path to the file or directory to delete.
            recursive (bool, optional): If True and the path is a directory,
                all contents will be recursively deleted. Defaults to False.

        Raises:
            FileNotFoundError: If the file or directory does not exist.
            OSError: If the directory is not empty and recursive is False.
        """
        full_path = self._resolve_path(path)
        if full_path.is_file():
            try:
                full_path.unlink()
            except OSError as e:
                raise OSError(f"Error deleting file: {path} (local)") from e
        elif full_path.is_dir():
            if recursive:
                try:
                    shutil.rmtree(full_path)
                except OSError as e:
                    raise OSError(f"Error recursively deleting directory: {path} (local)") from e
            else:
                if any(full_path.iterdir()):
                    raise OSError(
                        f"Directory is not empty: {path} (local). Use recursive=True to delete."
                    )
                try:
                    full_path.rmdir()
                except OSError as e:
                    raise OSError(f"Error deleting empty directory: {path} (local)") from e
        else:
            raise FileNotFoundError(f"File or directory not found: {path} (local)")

    def ls(
        self, path: str | Path = "", recursive: bool = False, logger: logging.Logger | None = None
    ) -> list[str]:
        """lists the content of a directory either recursively or non-recursively.

        Args:
            path (str | Path, optional): The path of the directory to list.
                Defaults to the base path.
            recursive (bool, optional): If True, lists all files and subdirectories recursively.
                If False, lists only immediate children (files and subdirectories).
            logger (logging.Logger, optional): The logger to use. Defaults to None.

        Returns:
            list[str]: A list of names (files and subdirectories) within the directory.

        Raises:
            NotADirectoryError: If the given path is not a directory.s
        """
        full_path = self._resolve_path(path)
        if not full_path.is_dir():
            raise NotADirectoryError(f"Path is not a directory: {path} (local)")
        if recursive:
            return [str(item.relative_to(self.base_path)) for item in full_path.rglob("*")]
        else:
            return [item.name for item in full_path.iterdir()]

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
        try:
            self._resolve_path(path).mkdir(parents=parents, exist_ok=exist_ok)
            logging.info("Successfully created directory: %s", path)
        except OSError as e:
            raise OSError(f"Error creating directory: {path} (local)") from e

    def get_metadata(self, path: str | Path) -> dict[str, str]:
        """Retrieves metadata for a file or directory.

        Args:
            path (str | Path): The path to the file or directory.

        Returns:
            dict[str, str]: An empty dictionary as local storage does not
            natively support arbitrary metadata.
        """
        return {}

    def set_metadata(self, path: str | Path, metadata: dict[str, str]):
        """Sets metadata for a file or directory.

        Args:
            path (str | Path): The path to the file or directory.
            metadata (dict[str, str]): The metadata to set (this operation
            is a no-op for local storage).
        """
        pass

    def move(
        self,
        source_path: str | Path,
        destination_path: str | Path,
        destination_storage: "DataStorage" = None,
    ):
        """Moves a file or directory from the source path to the destination path.
        Args:
            source_path (str | Path): The path of the item to move (relative to the base path).
            destination_path (str | Path): The destination path for the item (relative to the
                base path).
            destination_storage ('DataStorage', optional): If provided and is a
                different DataStorage instance, the move operation will occur
                between the two storage systems. Defaults to None (move within
                the same local storage).
        """
        source = self._resolve_path(source_path)
        if destination_storage is None or (
            isinstance(destination_storage, LocalDataStorage)
            and destination_storage.base_path == self.base_path
        ):
            destination_path = self._resolve_path(destination_path)
            self.mkdir(path=destination_path.parent, parents=True, exist_ok=True)
            try:
                shutil.move(str(source), str(destination_path))
            except OSError as error:
                raise OSError(
                    f"Error moving '{source_path}' to '{destination_path}' (local): {error}"
                ) from error
        else:
            destination_path = destination_storage._resolve_path(destination_path)
            destination_storage.mkdir(path=destination_path.parent, parents=True, exist_ok=True)
            try:
                with self.get(source_path) as data:
                    destination_storage.put(destination_path, data)
                self.delete(source_path)
            except Exception as error:
                raise Exception(
                    f"Error moving '{source_path}' to '{destination_path}' across storage "
                    f"types: {error}"
                ) from error

    def read_delta(self, path: str | Path) -> pl.DataFrame:
        """Reads a Delta table from the specified path into a Polars DataFrame.

        Args:
            path (str): The path of the Delta table to read.
        Returns:
            pl.DataFrame: The Polars DataFrame read from the Delta table.
        """

        full_path = self._resolve_path(path)
        try:
            df = pl.read_delta(full_path)
            return df
        except Exception as e:
            raise Exception(f"Error reading Delta table from path: {path} (local)") from e

    def write_delta(
        self,
        path: str | Path,
        data: pl.DataFrame,
        delta_merge_options: dict[str, str] | None = None,
        allow_schema_evolution: bool = False,
        partition_cols: list[str] | None = None,
    ):
        """Writes a Polars DataFrame to a Delta table at the specified path.

        Args:
            path (str): The path where the Delta table should be written.
            data (pl.DataFrame): The Polars DataFrame to write.
            partition_cols (list[str], optional): Columns to partition the Delta table by.
                Only used for initial write. Defaults to None.
            allow_schema_evolution (bool, optional): If True, allows schema evolution.
                Defaults to False.
            delta_merge_options (dict[str, str], optional): Options for Delta merge
                operations. Defaults to None.

        Returns:
            None

        Raises:
            TypeError
                If the DataFrame contains unsupported data types.
            ArrowInvalidError
                If the DataFrame contains data types that could not be cast to their
                primitive type.
        """

        if allow_schema_evolution and delta_merge_options is None:
            raise ValueError(
                "delta_merge_options must be provided when allow_schema_evolution is True."
            )

        if allow_schema_evolution:
            delta_merge_options = delta_merge_options | {"merge_schema": True}

        delta_path = self._resolve_path(path)
        delta_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            if not self.exists(delta_path):
                # first time write
                data.write_delta(
                    delta_path,
                    delta_write_options={
                        "partition_by": partition_cols,
                    },
                )
        except Exception as e:
            raise Exception(f"Error writing initial Delta table to path: {path} (local)") from e

        if self.exists(delta_path):
            logging.info(f"Merging data into existing Delta table at path: {path} (local)")
            (
                data.write_delta(
                    delta_path,
                    mode="merge",
                    delta_merge_options=delta_merge_options,
                    delta_write_options={
                        "schema_mode": "merge",
                    },
                )
                .when_matched_update_all()
                .when_not_matched_insert_all()
                .execute()
            )
