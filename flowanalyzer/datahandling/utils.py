"""Functions to handle Azure Blob Storage and AzureML Datastore
This module provides functions to create, remove, and register Azure Blob
Storage containers."""

import os
from typing import Optional

from azure.storage.blob import BlobServiceClient, ContainerClient
from azureml.core import Datastore, Workspace


def get_blob_service_client(workspace: Workspace) -> BlobServiceClient:
    """Get the BlobServiceClient for the AzureML workspace"""
    datastore = workspace.get_default_datastore()
    account_name = datastore.account_name
    account_key = datastore.account_key
    blob_service_client = BlobServiceClient(
        account_url=f"https://{account_name}.blob.core.windows.net", credential=account_key
    )
    return blob_service_client


def create_container(blob_service_client: BlobServiceClient, container_name: str):
    """Create a container in the blob storage account"""
    container_client = blob_service_client.create_container(container_name)
    print(f"Container '{container_name}' created successfully!")
    return container_client


def remove_container(blob_service_client: BlobServiceClient, container_name: str):
    """Remove a container in the blob storage account"""
    container_client = blob_service_client.get_container_client(container_name)
    container_client.delete_container()
    print(f"Container '{container_name}' removed successfully!")


def register_datastore_from_container(workspace: Workspace, container_name: str):
    """Register a datastore from the container in the blob storage account"""
    # Register the datastore in AzureML
    default_datastore = workspace.get_default_datastore()
    datastore_name = container_name.replace("-", "_")
    Datastore.register_azure_blob_container(
        workspace=workspace,
        datastore_name=datastore_name,
        container_name=container_name,
        account_name=default_datastore.account_name,
        account_key=default_datastore.account_key,
    )
    print(f"Datastore '{datastore_name}' registered successfully from container {container_name}!")


def upload_file_to_blob(
    local_file_path: str, container_client: ContainerClient, blob_path: str, overwrite: bool = False
):
    """Upload a file to the blob storage"""
    with open(local_file_path, "rb") as data:
        container_client.upload_blob(name=blob_path, data=data, overwrite=overwrite)
        print(f"Uploaded {blob_path} successfully!")


def get_relative_blob_path(
    local_file_path: str, local_folder_path: str, subfolder: Optional[str] = ""
) -> str:
    """Get the relative path of the blob from the local file path.
    Switches backslashes (windows os) to forward slashes (linux os)"""
    blob_path = os.path.relpath(local_file_path, start=local_folder_path)
    blob_path = blob_path.replace("\\", "/")
    blob_path = subfolder + "/" + blob_path if subfolder else blob_path
    return blob_path


def upload_files_to_container(
    files: list, container_client: ContainerClient, overwrite: bool = False
):
    """Upload multiple files to the blob storage"""
    for index, file in enumerate(files):
        blob_path = get_relative_blob_path(file, os.path.dirname(file))
        print(f"Uploading {index + 1}/{len(files)}: {blob_path}...")
        upload_file_to_blob(container_client, file, blob_path, overwrite=False)
    print("All files uploaded successfully!")


def delete_blob(blob_path: str, container_client: ContainerClient):
    """Delete a blob from the container"""
    container_client.delete_blob(blob_path)
    print(f"Blob '{blob_path}' deleted successfully!")
