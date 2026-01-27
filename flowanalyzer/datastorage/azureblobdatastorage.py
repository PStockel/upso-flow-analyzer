"""
Implements the DataStorage interface for interacting with Azure Blob Storage.

Uses the azure-storage-blob library to connect to and manage blobs
within a specified container. Supports connection strings and Azure AD
authentication.
"""

import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import polars as pl
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient, ContainerClient

from flowanalyzer.datastorage.datastoragebase import DataStorage


@dataclass
class AzureBlobConfig:
    """Configuration for Azure Blob Storage connection.
    Attributes:
        container_name (str): The name of the Azure Blob Storage container.
        account_url (str, optional): The URL of the Azure Storage account.
            Required when using Azure AD authentication. Defaults to None.
        credential (object, optional): An Azure AD credential object
            from the azure-identity library. Required when using Azure AD
            authentication. Defaults to None.
        connection_string (str, optional): The connection string to the
            Azure Storage account. Defaults to None.
        blob_service_client (BlobServiceClient, optional): A BlobServiceClient
            instance for interacting with the Azure Blob Storage account.
            Defaults to None.
        blob_path (str, optional): The path within the blob container.
            Defaults to an empty string.
    """

    container_name: str
    account_url: str | None = None
    credential: DefaultAzureCredential | None = None
    connection_string: str | None = None
    blob_service_client: BlobServiceClient = None
    blob_path: str = ""

    def __post_init__(self):
        """Post-initialization to ensure that either connection_string or
        account_url and credential are provided."""
        if not self.connection_string and (not self.account_url or not self.credential):
            raise ValueError(
                "Either connection_string or account_url and credential must be provided."
            )


class AzureBlobDataStorage(DataStorage):
    """
    Implementation of the DataStorage interface for Azure Blob Storage.
    """

    def __init__(self, config: AzureBlobConfig):
        """
        Initializes the AzureBlobDataStorage with the necessary credentials
        to connect to the specified container.

        Args:
            config (AzureBlobConfig): Configuration object containing the
                container name, account URL, credential, connection string,
                and optional blob service client and blob path.
        Raises:
            ValueError: If neither connection string nor account URL and
                credential are provided within the config.
            Exception: If there is an error accessing or creating the container.
        """
        self.config: AzureBlobConfig = config

        self.container_name = config.container_name
        self.base_path = config.blob_path

        self._blob_service_client: BlobServiceClient | None = None
        self._container_client: ContainerClient | None = None

    @property
    def blob_service_client(self) -> BlobServiceClient:
        """Initializes and returns the BlobServiceClient."""
        if self._blob_service_client is None:
            if self.config.blob_service_client:
                self._blob_service_client = self.config.blob_service_client
            elif self.config.connection_string:
                self._blob_service_client = BlobServiceClient.from_connection_string(
                    self.config.connection_string
                )
            elif self.config.account_url and self.config.credential:
                self._blob_service_client = BlobServiceClient(
                    self.config.account_url, credential=self.config.credential
                )
            else:
                raise ValueError(
                    "Either connection_string or account_url and credential must be provided for "
                    "AzureBlobDataStorage."
                )
        return self._blob_service_client

    @property
    def container_client(self) -> ContainerClient:
        """Initializes and returns the ContainerClient for the specified container."""
        if self._container_client is None:
            self._container_client = self.blob_service_client.get_container_client(
                self.container_name
            )
            try:
                if not self._container_client.exists():
                    self._container_client.create_container()
                    logging.info("Successfully created container: %s", self.container_name)
                else:
                    logging.info("Container '%s' already exists.", self.container_name)
            except Exception as error:
                raise Exception(
                    f"Error accessing or creating container '{self.container_name}': {error}"
                ) from error
        return self._container_client

    @property
    def remote_storage_kwargs(self) -> dict:
        """Returns storage options and credential provider for remote Delta operations."""
        credential_provider = pl.CredentialProviderAzure(
            credential=self.blob_service_client.credential
        )

        storage_options = {
            "account_name": self.container_client.account_name,
        }

        return {
            "storage_options": storage_options,
            "credential_provider": credential_provider,
        }

    def _resolve_path(self, path: str | Path) -> str:
        """Resolves the blob path by ensuring it starts with the base_path."""
        if isinstance(path, Path):
            path = str(path).replace("\\", "/")
        if not path.startswith(self.base_path):
            path = f"{self.base_path}/{path}" if self.base_path else path
        return path.strip("/")

    def _get_blob_client(self, path: str | Path) -> BlobServiceClient:
        """Returns a BlobClient for the given path within the container."""
        path = self._resolve_path(path)
        return self.container_client.get_blob_client(path)

    def exists(self, path: str | Path) -> bool:
        """Checks if a blob exists at the given path.

        Args:
            path (str | Path): The path of the blob to check.

        Returns:
            bool: True if the blob exists, False otherwise.

        Raises:
            Exception: If there is an error checking the existence of the blob.
        """
        path = self._resolve_path(path)
        try:
            return self._get_blob_client(path).exists()
        except Exception as e:
            raise Exception(
                f"Error checking existence of '{path}' (Azure Blob Storage): {e}"
            ) from e

    def is_file(self, path: str | Path) -> bool:
        """Checks if a blob exists at the given path (Blobs are treated as files).

        Args:
            path (str | Path): The path of the blob to check.

        Returns:
            bool: True if a blob exists at the path, False otherwise.
        """
        path = self._resolve_path(path)
        return self.exists(path)

    def is_dir(self, path: str | Path) -> bool:
        """Check if the given path is a directory within the container.

        Args:
            path (str | Path): The directory path to check.

        Returns:
            bool: True if the directory exists, False otherwise.
        """
        path = self._resolve_path(path)
        return any(self.container_client.list_blobs(name_starts_with=path + "/"))

    def get(self, path: str | Path) -> BinaryIO:
        """Returns a file-like object for reading the content of a blob.

        Args:
            path (str | Path): The path of the blob to read.

        Returns:
            BinaryIO: A file-like object containing the blob's content.

        Raises:
            FileNotFoundError: If the blob does not exist.
            Exception: If there is an error retrieving the blob.
        """
        path = self._resolve_path(path)
        try:
            blob_client = self._get_blob_client(path)
            return io.BytesIO(blob_client.download_blob().readall())
        except ResourceNotFoundError as e:
            raise FileNotFoundError(f"Blob not found: {path} (Azure Blob Storage)") from e
        except Exception as e:
            raise Exception(f"Error retrieving '{path}' (Azure Blob Storage): {e}") from e

    def put(self, path: str | Path, data: BinaryIO | bytes):
        """Saves data to a blob at the specified path.

        Args:
            path (str | Path): The path where the blob should be saved.
            data (BinaryIO | bytes): The data to be saved, either as a
                file-like object (in binary read mode) or as bytes.

        Raises:
            Exception: If there is an error saving the blob.
        """
        path = self._resolve_path(path)
        try:
            blob_client = self._get_blob_client(path)
            blob_client.upload_blob(data, overwrite=True)
        except Exception as e:
            raise Exception(f"Error saving to '{path}' (Azure Blob Storage): {e}") from e

    def delete(self, path: str | Path, recursive: bool = False):
        """Deletes a blob or a 'directory' (prefix) with all its contents.

        Args:
            path (str | Path): The path of the blob or prefix to delete.
            recursive (bool, optional): If True and the path is a prefix,
                all blobs with that prefix will be deleted. Defaults to False.

        Raises:
            Exception: If there is an error deleting the blob(s).
        """
        path = self._resolve_path(path)
        try:
            if not recursive:
                self._get_blob_client(path).delete_blob()
            else:
                blobs_to_delete = self.container_client.list_blobs(name_starts_with=path)
                for blob in blobs_to_delete:
                    self._get_blob_client(blob.name).delete_blob()
        except ResourceNotFoundError:
            pass  # Deleting a non-existent resource is not an error
        except Exception as e:
            raise Exception(f"Error deleting '{path}' (Azure Blob Storage): {e}") from e

    def ls(
        self, path: str | Path = "", recursive: bool = False, logger: logging.Logger | None = None
    ) -> list[str]:
        """Lists the blobs and 'subdirectories' directly under the given path.

        Args:
            path (str | Path, optional): The path to list. Defaults to the root.
            recursive (bool, optional): If True, lists all blobs recursively under the path.
                If False, lists only immediate children (files and subdirectories).
            logger (logging.Logger, optional): The logger to use. Defaults to None.


        Returns:
            list[str]: A list of blob names (recursive) or immediate child names (non-recursive)
            directly under the given path.

        Raises:
            Exception: If there is an error listing the blobs.
        """
        path = self._resolve_path(path)
        blob_storage_path = path + "/" if path and not path.endswith("/") else ""
        if recursive:
            try:
                if logger:
                    logger.info(f"Recursively listing blobs under path: {path}")
                start_time = time.time()
                blobs = self.container_client.list_blobs(name_starts_with=blob_storage_path)
                listing_time = time.time()
                if logger:
                    logger.info(
                        f"[TIMING] Found blobs under path: {path}."
                        f" Took {listing_time - start_time} seconds."
                    )
                sorted_blobs = sorted(
                    [blob.name for blob in blobs if blob.name.startswith(blob_storage_path)]
                )
                if logger:
                    logger.info(
                        f"[TIMING] Completed recursive listing under path: {path}. "
                        f"Total blobs found: {len(sorted_blobs)}. "
                        f"Took {time.time() - listing_time} seconds."
                    )
                return sorted_blobs
            except Exception as error:
                raise Exception(
                    f"Error recursively listing '{path}' (Azure Blob Storage): {error}"
                ) from error
        else:
            try:
                blobs = self.container_client.list_blobs(name_starts_with=blob_storage_path)
                items = set()
                for blob in blobs:
                    remainder = blob.name[len(blob_storage_path) :]
                    if remainder:
                        items.add(remainder.split("/")[0])
                return sorted(items)
            except Exception as error:
                raise Exception(f"Error listing '{path}' (Azure Blob Storage): {error}") from error

    def mkdir(self, path: str | Path, parents: bool = True, exist_ok: bool = True):
        """Creates a 'directory' (by creating a zero-byte blob with a trailing slash).

        Args:
            path (str | Path): The path of the 'directory' to create.
            parents (bool, optional): Not applicable for Blob Storage
                as Blob Storage doesn't have a hierarchical file system. Defaults to True.
            exist_ok (bool, optional): If True, no error will be raised if the
                'directory' already exists. Defaults to True.

        Raises:
            Exception: If there is an error creating the 'directory'.
        """
        path = self._resolve_path(path)
        try:
            blob_client = self._get_blob_client(path + "/")
            if not self.exists(path + "/") or not exist_ok:
                blob_client.upload_blob(b"", overwrite=exist_ok)
                logging.info("Successfully created directory: %s", path)
        except Exception as error:
            raise Exception(
                f"Error creating 'directory' '{path}' (Azure Blob Storage): {error}"
            ) from error

    def get_metadata(self, path: str | Path) -> dict[str, str]:
        """Retrieves metadata for a blob.

        Args:
            path (str | Path): The path of the blob.

        Returns:
            dict[str, str]: A dictionary containing the blob's metadata.
            Returns an empty dictionary if the blob is not found.

        Raises:
            Exception: If there is an error retrieving the metadata.
        """
        path = self._resolve_path(path)
        try:
            blob_client = self._get_blob_client(path)
            properties = blob_client.get_blob_properties()
            return properties.metadata
        except ResourceNotFoundError:
            return {}
        except Exception as error:
            raise Exception(
                f"Error retrieving metadata for '{path}' (Azure Blob Storage): {error}"
            ) from error

    def set_metadata(self, path: str | Path, metadata: dict[str, str]):
        """Sets metadata for a blob.

        Args:
            path (str | Path): The path of the blob.
            metadata (dict[str, str]): A dictionary containing the metadata to set.

        Raises:
            Exception: If there is an error setting the metadata.
        """
        path = self._resolve_path(path)
        try:
            blob_client = self._get_blob_client(path)
            blob_client.set_blob_metadata(metadata)
        except Exception as error:
            raise Exception(
                f"Error setting metadata for '{path}' (Azure Blob Storage): {error}"
            ) from error

    def move(
        self,
        source_path: str | Path,
        destination_path: str | Path,
        destination_storage: "DataStorage" = None,
    ):
        """Moves a blob from the source path to the destination path.

        Args:
            source_path (str | Path): The path of the blob to move.
            destination_path (str | Path): The destination path for the blob.
            destination_storage ('DataStorage', optional): If provided and is a
                different DataStorage instance, the move operation will occur
                between the two storage systems (download and upload).
                Defaults to None (move within the same Blob Storage container).

        Raises:
            FileNotFoundError: If the source blob does not exist.
            Exception: If there is an error moving the blob.
        """
        source_path = self._resolve_path(source_path)
        if destination_storage is None or (
            isinstance(destination_storage, AzureBlobDataStorage)
            and destination_storage.container_client.account_name
            == self.container_client.account_name
            and destination_storage.container_name == self.container_name
        ):
            try:
                destination_path = self._resolve_path(destination_path)
                source_blob_client = self._get_blob_client(source_path)
                destination_blob_client = self._get_blob_client(destination_path)

                copy_source_url = source_blob_client.url
                copy_operation = destination_blob_client.start_copy_from_url(copy_source_url)

                while True:
                    copy_status = destination_blob_client.get_blob_properties(
                        lease=copy_operation
                    ).copy.status
                    if copy_status == "success":
                        break
                    elif copy_status in ["failed", "aborted"]:
                        raise Exception(
                            f"Error copying '{source_path}' to '{destination_path}' "
                            f"(Azure Blob Storage): Copy status: {copy_status}"
                        )
                    time.sleep(1)

                source_blob_client.delete_blob()

            except ResourceNotFoundError as error:
                raise FileNotFoundError(
                    f"Source blob not found: {source_path} (Azure Blob Storage)"
                ) from error
            except Exception as error:
                raise Exception(
                    f"Error moving '{source_path}' to '{destination_path}' "
                    f"(Azure Blob Storage): {error}"
                ) from error
        else:
            destination_path = destination_storage._resolve_path(destination_path)
            try:
                with self.get(source_path) as data:
                    destination_storage.put(destination_path, data)
                self.delete(source_path)
            except Exception as error:
                raise Exception(
                    f"Error moving '{source_path}' to '{destination_path}' "
                    f"across storage types: {error}"
                ) from error

    def _get_delta_full_path(self, path: str | Path) -> str:
        """Returns the full path for Delta operations.

        Args:
            path (str | Path): The relative path to the Delta table.

        Returns:
            str: The full ABFS path to use for Delta operations.
        """
        delta_path = self._resolve_path(path)
        return f"abfs://{self.container_name}/{delta_path}"

    def _get_delta_kwargs(self) -> dict:
        """Returns additional kwargs for Delta operations.

        Returns:
            dict: Dictionary with storage options and credential provider for Azure.
        """
        return self.remote_storage_kwargs
