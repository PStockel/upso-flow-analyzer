"""
Unit tests for the create_data_storage factory function.

These tests verify that the factory function correctly instantiates the
appropriate DataStorage subclass (LocalDataStorage or AzureBlobDataStorage)
based on the provided path and environment variables.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from flowanalyzer.datastorage.azureblobdatastorage import AzureBlobDataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage


def test_create_local_storage_with_file_prefix(tmp_path):
    """Tests creating LocalDataStorage with a 'file://' prefix."""
    test_dir = tmp_path / "test_data"
    storage = create_data_storage(f"file://{test_dir}")
    assert isinstance(storage, LocalDataStorage)
    assert str(storage.base_path) == str(test_dir.resolve())


def test_create_local_storage_without_prefix(tmp_path):
    """Tests creating LocalDataStorage without a specific prefix (defaults to local)."""
    storage = create_data_storage(f"{tmp_path}/local_data")
    assert isinstance(storage, LocalDataStorage)
    assert str(storage.base_path) == str(Path(f"{tmp_path}/local_data").resolve())


def test_create_azure_blob_storage_with_connection_string():
    """Tests creating AzureBlobDataStorage using a connection string, with Azure SDK mocked."""

    # Patch AzureBlobDataStorage so no real Azure calls are made
    with patch(
        "flowanalyzer.datastorage.datastoragefactory.AzureBlobDataStorage"
    ) as mock_azureblobstorage:
        mock_instance = MagicMock()
        mock_azureblobstorage.return_value = mock_instance

        storage = create_data_storage("az://test-container/test_blob")

        # Check that the factory returns the mocked instance
        assert storage is mock_instance
        mock_azureblobstorage.assert_called_once()
        # Optionally, check that the config was created with the correct container name
        args, kwargs = mock_azureblobstorage.call_args
        assert kwargs["config"].container_name == "test-container"


def test_create_azure_blob_storage_with_account_name(monkeypatch):
    """Tests creating AzureBlobDataStorage using account name and DefaultAzureCredential."""
    # remove connection string to force account name usage
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    with patch(
        "flowanalyzer.datastorage.datastoragefactory.AzureBlobDataStorage"
    ) as mock_azureblobstorage:
        mock_instance = MagicMock(spec=AzureBlobDataStorage)
        mock_azureblobstorage.return_value = mock_instance

        storage = create_data_storage("az://test-container/test_blob")

        assert storage is mock_instance
        mock_azureblobstorage.assert_called_once()
        args, kwargs = mock_azureblobstorage.call_args
        assert kwargs["config"].container_name == "test-container"


def test_create_azure_blob_storage_no_credentials(monkeypatch):
    """Tests that ValueError is raised if no Azure credentials are provided."""
    monkeypatch.delenv("AZURE_STORAGE_CONNECTION_STRING", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME", raising=False)
    with pytest.raises(
        ValueError,
        match="Environment variables AZURE_STORAGE_CONNECTION_STRING or "
        "AZURE_STORAGE_ACCOUNT_NAME must be set for Azure Blob Storage access.",
    ):
        create_data_storage("az://test-container/test_blob")


def test_create_azure_blob_storage_invalid_path():
    """Tests that ValueError is raised for an invalid Azure Blob Storage path format."""
    wrong_path = "az://test-container\\invalid_blob"
    with pytest.raises(
        ValueError,
        match=(
            r"Invalid Azure Blob Storage path format: az://test-container\\invalid_blob\. "
            r"Path must not contain backslashes \('\\'\)\."
        ),
    ):
        create_data_storage(wrong_path)


def test_create_mounted_blob_storage():
    """Tests creating LocalDataStorage for a mounted Azure Blob Storage path (Azure ML)."""
    # Simulate a mounted Azure Blob Storage path
    with patch.object(Path, "mkdir") as mock_mkdir:
        mount_path = os.getenv("AZUREML_DATAREFERENCE_MY_MOUNTED_DATA")
        storage = create_data_storage(mount_path)
        assert isinstance(storage, LocalDataStorage)
        # Use Path for OS-independent comparison
        assert Path(storage.base_path) == Path(mount_path).resolve()
        mock_mkdir.assert_called()
