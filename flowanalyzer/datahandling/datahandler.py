"""DataFileSystem is a class that provides a unified interface for
accessing data stored in  Azure Blob Storage and local file systems.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import fsspec
from azureml.core import Workspace


@dataclass
class ContainerConfig:
    """ContainerConfig is a data class that holds the configuration for the
    azure data container."""

    container_name: str
    subdirectory: str = ""


class DataFileSystem:
    """DataFileSystem is a class that provides a unified interface for
    accessing data stored in  Azure Blob Storage and local file systems.
    It abstracts the differences between the two storage types,
    allowing users to interact with files in a consistent manner.
    It can be used in both Azure ML jobs and local development environments.
    """

    def __init__(self, config: Optional[ContainerConfig]):
        """Initializes the DataFileSystem with a given
        configuration.

        Args:
            config (Optional[ContainerConfig]): Configuration for the data
                                                container for local/Notebook
                                                development.
                                                Not required in Azure ML jobs.
        """
        self._setup_filesystem()
        self.config = config

    def _is_azure_ml_job(self):
        return os.getenv("AZUREML_RUN_ID") is not None

    def _setup_filesystem(self):
        """Set up the file system based on the environment
        (Azure ML job or local)."""
        if self._is_azure_ml_job():
            self._setup_mount_fssepc()
        else:
            # Notebook or local dev: stream from blob
            self._setup_azure_fsspec()

    def _setup_azure_fsspec(self):
        """Set up the file system for Azure Blob Storage using fsspec."""
        ws = Workspace.from_config()
        ds = ws.get_default_datastore()
        self._fs = fsspec.filesystem(
            "az",
            account_name=ds.account_name,
            account_key=ds.account_key,
        )
        if self.config.subdirectory:
            self.base_path = f"az://{self.config.container_name}/{self.config.subdirectory}"
        else:
            self.base_path = f"az://{self.config.container_name}"

    def _setup_mount_fssepc(self):
        """Set up the file system for Azure ML job."""
        self._fs = fsspec.filesystem("file")
        working_dir = os.getenv("AZUREML_CR_EXECUTION_WORKING_DIR_PATH")
        wdls = working_dir.split("/")
        job_path = os.path.join(*wdls[:-2])
        mounted_data_path = os.path.join(job_path, "cap", "data-capability", "wd")
        mounted_data_path = os.sep + mounted_data_path

        self.base_path = os.sep + mounted_data_path

    def open(self, file_path: str, mode="rb"):
        """Open a file in the specified path relative to the base path."""

        full_path = self._get_full_path(file_path)
        yield self._fs.open(full_path, mode=mode)

    def ls(self, dir_path: Optional[str | Path]):
        """List files in the specified path relative to the base path."""

        if dir_path:
            full_path = self._get_full_path(dir_path)
        else:
            full_path = self.base_path

        return self._fs.ls(full_path)

    def glob(self, dir_path: Optional[str | Path], file_pattern: str = "*"):
        """Recursively list files in the specified path relative to the base
        path matching the file pattern."""
        if dir_path:
            dir_path = self._get_full_path(dir_path)
            pattern_path = os.path.join(dir_path, file_pattern)
        else:
            pattern_path = os.path.join(self.base_path, file_pattern)
        return self._fs.glob(pattern_path)

    def exists(self, path: str | Path):
        """Check if a file exists in the specified path."""
        full_path = self._get_full_path(path)
        return self._fs.exists(full_path)

    @staticmethod
    def _get_str_from_path(path: str | Path) -> str:
        """Convert a path to a string, replacing backslashes with forward
        slashes."""
        return str(path).replace("\\", "/")

    def _get_full_path(self, path: Optional[str | Path]) -> str:
        """
        Resolves a given path to ensure it is absolute and includes the base
        path.

        Args:
            relative_path (str): The path to resolve, which can be relative or
            absolute.

        Returns:
            str: The resolved absolute path.
        """
        # Convert Path object to string if necessary
        path = self._get_str_from_path(path)

        # Check if the path already includes the base path
        if path.startswith(self.base_path):
            return path  # Return as is if it's already absolute

        # Otherwise, join it with the base path
        return os.path.join(self.base_path, path)
