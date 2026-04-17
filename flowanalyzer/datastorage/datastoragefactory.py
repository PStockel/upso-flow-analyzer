"""
Factory function for creating instances of different DataStorage implementations
based on the provided path.

This module handles the logic for determining the appropriate DataStorage class
(LocalDataStorage or AzureBlobDataStorage) and instantiating it with the
necessary configuration based on the path prefix and environment variables.
"""

import logging
import os

from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

from flowanalyzer.datastorage.azureblobdatastorage import AzureBlobConfig, AzureBlobDataStorage
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage

load_dotenv()


def get_joined_path(base_path: str, subfolders: list[str]) -> str:
    """
    Generates a file path by joining base_path and subfolders using the separators
    found in base_path

    Args:
        base_path (str): The base path to which subfolders will be appended.
        subfolders (list[str]): A list of subfolder names to append to the base path.
    Returns:
        str: The joined path as a string.
    """
    # Filter out empty strings to avoid double separators
    non_empty_subfolders = [folder for folder in subfolders if folder]

    if "\\" in base_path:
        return base_path + "\\" + "\\".join(non_empty_subfolders)
    elif "/" in base_path:
        return base_path + "/" + "/".join(non_empty_subfolders)
    else:
        return os.path.join(base_path, *non_empty_subfolders)


def create_data_storage(path: str, account_name: str = "") -> DataStorage:
    """
    Creates an instance of a DataStorage implementation based on the provided path.

    The path determines the type of storage to be accessed:
    - Paths starting with 'az://', 'azureml://', or 'wasbs://' will create an
        AzureBlobDataStorage instance.
    - Paths starting with '/mnt/azureml/' are recognized as Azure ML mounted datastore names
        and will create a LocalDataStorage instance pointing to the mount path.
    - Paths starting with 'file:' or 'file://' will strip the URI prefix and create a
        LocalDataStorage instance.
    - Paths starting with 'mlflow-artifacts:' (MLflow proxy artifact URIs used when running
        a local MLflow server) will be converted to the default local artifact directory
        './mlartifacts/' and create a LocalDataStorage instance.
    - All other paths will default to creating a LocalDataStorage instance with the given
        path as the base.

    For Azure Blob Storage, authentication is attempted using the
    'AZURE_STORAGE_ACCOUNT_NAME_IN' and 'AZURE_STORAGE_ACCOUNT_NAME_OUT' environment variables
    (in which case DefaultAzureCredential is used).

    Args:
        path: The path or URI for the storage location.
        account_name: Optional account name for Azure Blob Storage. If not provided, it will be
            determined based on the container name.

    Returns:
        An instance of a concrete DataStorage subclass.

    Raises:
        ValueError: Propagated from helper functions if the Azure Blob Storage path format is
            invalid or if neither connection string nor account name is found in the
            environment variables for Azure Blob Storage.
        ImportError: Propagated from helper functions if required Azure packages are not installed.
    """
    if path.startswith(("az://", "azureml://", "wasbs://")):
        container_name, blob_path = _handle_azure_path(path)
        return _setup_azure_blob_storage(
            container_name=container_name, account_name=account_name, blob_path=blob_path
        )
    elif path.startswith("/mnt/azureml/"):
        logging.info(f"Mount point of new data storage: {path}")
        return LocalDataStorage(base_path=path)
    elif path.startswith(("file:", "file://")):
        path = _handle_file_uri(path)
        return LocalDataStorage(base_path=path)
    elif path.startswith("mlflow-artifacts:"):
        local_path = path.replace("mlflow-artifacts:", "mlartifacts")
        logging.info(f"Mlflow-proxy detected. Using local storage at: {local_path}")
        return LocalDataStorage(base_path=local_path)
    else:
        # Fallback if no other conditions are met
        logging.info(f"Using local data storage for path: {path}")
        return LocalDataStorage(base_path=path)


def _handle_file_uri(uri_path: str) -> str:
    """Handles file URI paths by converting them to local file paths.

    Args:
        uri_path (str): The file URI path to convert.

    Returns:
        str: The local file path.
    """
    if uri_path.startswith("file://"):
        local_path = uri_path[7:]  # Remove "file://" prefix
    elif uri_path.startswith("file:"):
        local_path = uri_path[5:]  # Remove "file:" prefix
    else:
        local_path = uri_path
    return local_path


def _handle_azure_path(path: str) -> tuple[str, str]:
    """
    Extracts the container name and blob path from an Azure Blob Storage or Azure ML path.
    Args:
        path (str): The Azure Blob Storage or Azure ML path.
    Returns:
        tuple: A tuple containing the container name and blob path.
    Raises:
        ValueError: If the path does not start with 'az://' or 'azureml://
    """
    container_name = ""
    blob_path = ""

    if not path.startswith(("az://", "azureml://", "wasbs://")):
        raise ValueError(
            f"Invalid Azure Blob Storage path format: {path}."
            "Path must start with 'az://' for Azure Blob Storage"
            + ",'azureml://' or 'wasbs://' for Azure ML paths."
        )
    if "\\" in path:
        raise ValueError(
            f"Invalid Azure Blob Storage path format: {path}. "
            "Path must not contain backslashes ('\\')."
        )

    if path.startswith("az://"):
        container_name, blob_path = path[5:].split("/", 1) if "/" in path[5:] else (path[5:], "")
    elif path.startswith("azureml://"):
        # azureml:// urls have the form ....datastores/<datastorage>/paths/<blob_path>
        # typically datastorage name is equal to the container name except "_"
        # is replaced by "-"
        path_split = path[10:].split("paths", 1)
        container_name = path_split[0].strip("/").split("/")[-1].replace("_", "-")
        blob_path = path_split[-1].strip("/") if path_split[-1] else ""
    elif path.startswith("wasbs://"):
        # wasbs:// urls have the form wasbs://
        # <container_name>@<account-name>.blob.core.windows.net/<blob-path>
        path_split = path[8:].split("@", 1)
        container_name = path_split[0]
        blob_path = path_split[1].split("/", 1)
        blob_path = blob_path[1].strip("/") if len(blob_path) > 1 else ""
    else:
        raise ValueError(f"Invalid azure path format: {path}.")

    return container_name, blob_path


def _setup_azure_blob_storage(  # noqa PLR0912, C901
    container_name: str, account_name: str = "", blob_path: str = ""
) -> AzureBlobDataStorage:
    """
    Sets up Azure Blob Storage access using the provided container name and blob path.
    Args:
        container_name (str): The name of the Azure Blob Storage container.
        account_name (str, optional): The name of the Azure Storage account. If not provided,
            it will be determined based on the container name.
        blob_path (str, optional): The path within the container. Defaults to "".
    Returns:
        AzureBlobDataStorage: An instance of AzureBlobDataStorage configured with the provided
            container name and blob path.
    Raises:
        ValueError: If AZURE_STORAGE_ACCOUNT_NAME_IN or AZURE_STORAGE_ACCOUNT_NAME_OUT is not set
            environment variables are set, or if the provided container name or blob path are
            invalid.
        ImportError: If the 'azure-storage-blob' or 'azure-identity' packages are not installed.
    """
    if not account_name:
        if container_name in ["iothub"]:
            account_name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME_IN")
            if not account_name:
                raise ValueError(
                    "Environment variable AZURE_STORAGE_ACCOUNT_NAME_IN must be set for Azure Blob "
                    f"Storage access for container '{container_name}'."
                )
        elif container_name in ["results", "models", "reference", "datasets", "deltalake"]:
            account_name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME_OUT")
            if not account_name:
                raise ValueError(
                    f"Environment variable AZURE_STORAGE_ACCOUNT_NAME_OUT must be set for Azure "
                    f"Blob Storage access for container '{container_name}'."
                )
        else:
            raise ValueError(
                f"Can not determine account name for container '{container_name}'. "
                "Expected 'iothub', 'results', 'models', 'datasets' or 'reference'."
            )
    elif account_name == "in":
        account_name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME_IN")
        if not account_name:
            raise ValueError(
                "Environment variable AZURE_STORAGE_ACCOUNT_NAME_IN must be set for Azure Blob "
                f"Storage access for container '{container_name}'."
            )
    elif account_name == "out":
        account_name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME_OUT")
        if not account_name:
            raise ValueError(
                "Environment variable AZURE_STORAGE_ACCOUNT_NAME_OUT must be set for Azure Blob "
                f"Storage access for container '{container_name}'."
            )
    try:
        try:
            config = AzureBlobConfig(
                container_name=container_name,
                credential=DefaultAzureCredential(),
                account_url=f"https://{account_name}.blob.core.windows.net",
                blob_path=blob_path,
            )
            return AzureBlobDataStorage(config=config)
        except ImportError as error:
            raise ImportError(
                "The 'azure-identity' package must be installed to use Azure AD "
                "authentication for Azure Blob Storage."
            ) from error
    except ValueError as error:
        raise ValueError(
            f"Invalid Azure Blob Storage path format: az://{container_name}/{blob_path}. Expected "
            f"'az://<container-name>/<blob-path>'. {error}"
        ) from error
    except ImportError as error:
        raise ImportError(
            "The 'azure-storage-blob' package must be installed to use Azure Blob Storage."
        ) from error
