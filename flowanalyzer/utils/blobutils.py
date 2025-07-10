"""Functions to handle Azure Blob Storage and AzureML Datastore
This module provides functions to create, remove, and register Azure Blob
Storage containers."""

import logging
import os
from pathlib import Path
from typing import Optional

from azure.storage.blob import BlobServiceClient, ContainerClient
from azureml.core import Datastore, Workspace

from flowanalyzer.utils.clusterutils import get_az_config


def get_azml_workspace() -> Workspace:
    """
    Get the AzureML workspace from the environment variables.
    The workspace is created using the default subscription and resource group.

    Returns:
        Workspace: AzureML workspace object.
    """
    az_config = get_az_config()
    workspace = Workspace(
        subscription_id=az_config["AZURE_SUBSCRIPTION_ID"],
        resource_group=az_config["AZURE_RESOURCE_GROUP"],
        workspace_name=az_config["AZURE_ML_WORKSPACE_NAME"],
    )
    return workspace


def get_blob_service_client_from_workspace(azml_workspace: Workspace) -> BlobServiceClient:
    """
    Get the BlobServiceClient from the AzureML workspace.
    Uses the default datastore of the workspace to access the blob storage account.

    Args:
        azml_workspace:   AzureML workspace object.

    Returns:
        BlobServiceClient: BlobServiceClient object to interact with the blob storage.
    """

    datastore = azml_workspace.get_default_datastore()
    account_name = datastore.account_name
    account_key = datastore.account_key
    blob_service_client = BlobServiceClient(
        account_url=f"https://{account_name}.blob.core.windows.net", credential=account_key
    )
    return blob_service_client


def register_container_in_workspace_datastore(workspace: Workspace, container_name: str):
    """
    Register a blob container in the AzureML workspace datastore.
    This allows the container to be accessed as a datastore in AzureML.

    Args:
        workspace:      AzureML workspace object.
        container_name: Name of the blob container to register.
    """
    default_datastore = workspace.get_default_datastore()
    datastore_name = container_name.replace("-", "_")
    Datastore.register_azure_blob_container(
        workspace=workspace,
        datastore_name=datastore_name,
        container_name=container_name,
        account_name=default_datastore.account_name,
        account_key=default_datastore.account_key,
    )
    logging.info(
        f"Datastore '{datastore_name}' registered successfully from container {container_name}!"
    )


def get_str_from_path(path: str | Path) -> str:
    """Convert a path to a string and normalizing path separators to forward
    slashes for cross-platform and fsspec compatibility.

    Args:
        path: The path segment to be normalized.

    Returns:
        str: path segment normalized to forward slashes.
    """
    return str(path).replace("\\", "/")


def get_relative_blob_path(
    local_file_path: str, local_folder_path: str, subfolder: Optional[str] = ""
) -> str:
    """Get the relative path of the blob from the local file path.
    Switches backslashes (Windows os) to forward slashes (linux os)"""
    blob_path = os.path.relpath(local_file_path, start=local_folder_path)
    blob_path = get_str_from_path(blob_path)
    blob_path = subfolder + "/" + blob_path if subfolder else blob_path
    return blob_path


def upload_file_to_blob(
    local_file_path: str, container_client: ContainerClient, blob_path: str, overwrite: bool = False
):
    """
    Upload a file from the local_file_path to the blob_path in the blob storage container.
    If overwrite is True, the file will be overwritten if it already exists.

    Args:
        local_file_path:    Path to the local file to be uploaded.
        container_client:   Client for the blob storage container.
        blob_path:          Path in the blob storage where the file will be uploaded.
        overwrite:          Whether to overwrite file in blob if it already exists.
    """
    with open(local_file_path, "rb") as data:
        container_client.upload_blob(name=blob_path, data=data, overwrite=overwrite)
        logging.info(msg=f"Uploaded {blob_path} successfully!")


def upload_files_to_container(
    files: list[str], container_client: ContainerClient, overwrite: bool = False
):
    """
    Upload a list of files to the blob storage container.
    Args:
        files:              List of file paths to be uploaded.
        container_client:   Container client for the blob storage.
        overwrite:          Whether to overwrite files in blob if they already exist.
    """
    for index, file in enumerate(files):
        blob_path = get_relative_blob_path(file, os.path.dirname(file))
        logging.info(f"Uploading {index + 1}/{len(files)}: {blob_path}...")
        upload_file_to_blob(file, container_client, blob_path, overwrite=overwrite)
    logging.info("All files uploaded successfully!")
