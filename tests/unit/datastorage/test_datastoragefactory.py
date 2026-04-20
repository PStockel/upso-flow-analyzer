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


def test_create_local_storage_on_os_path(tmp_path):
    """Tests creating LocalDataStorage without a specific prefix (defaults to local)."""
    storage = create_data_storage(f"{tmp_path}/local_data")
    assert isinstance(storage, LocalDataStorage)
    assert str(storage.base_path) == str(Path(f"{tmp_path}/local_data").resolve())


@pytest.mark.parametrize(
    "path, expected_container",
    [
        ("az://iothub/test_blob", "iothub"),
        ("az://results/test_blob", "results"),
        ("az://models/test_blob", "models"),
        ("az://reference/test_blob", "reference"),
    ],
)
def test_create_azure_blob_storage_with_account_name(monkeypatch, path, expected_container):
    """Tests creating AzureBlobDataStorage using account name and DefaultAzureCredential."""
    with patch(
        "flowanalyzer.datastorage.datastoragefactory.AzureBlobDataStorage"
    ) as mock_azureblobstorage:
        mock_instance = MagicMock(spec=AzureBlobDataStorage)
        mock_azureblobstorage.return_value = mock_instance

        storage = create_data_storage(path)

        assert storage is mock_instance
        mock_azureblobstorage.assert_called_once()
        _, kwargs = mock_azureblobstorage.call_args
        assert kwargs["config"].container_name == expected_container


def test_create_azure_blob_storage_invalid_container(monkeypatch):
    """Tests that ValueError is raised if no Azure credentials are provided."""
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME_IN", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME_OUT", raising=False)
    with pytest.raises(ValueError):
        create_data_storage("az://test-container/test_blob")


def test_create_azure_blob_storage_no_credentials(monkeypatch):
    """Tests that ValueError is raised if no Azure credentials are provided."""
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME_IN", raising=False)
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME_OUT", raising=False)
    with pytest.raises(
        ValueError,
        match=r"Environment variable AZURE_STORAGE_ACCOUNT_NAME_IN must be set for Azure Blob "
        r"Storage access for container 'iothub'.",
    ):
        create_data_storage("az://iothub/test_blob")
    with pytest.raises(
        ValueError,
        match=r"Environment variable AZURE_STORAGE_ACCOUNT_NAME_OUT must be set for Azure Blob "
        r"Storage access for container 'results'.",
    ):
        create_data_storage("az://results/test_blob")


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


def test_create_azure_blob_storage_with_explicit_account_name(monkeypatch):
    """Tests creating AzureBlobDataStorage with an explicit account_name parameter."""
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME_IN", "test-account-in")
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME_OUT", "test-account-out")

    with patch(
        "flowanalyzer.datastorage.datastoragefactory.AzureBlobDataStorage"
    ) as mock_azureblobstorage:
        mock_instance = MagicMock(spec=AzureBlobDataStorage)
        mock_azureblobstorage.return_value = mock_instance

        storage = create_data_storage(
            "az://custom-container/test_blob", account_name="my-custom-account"
        )

        assert storage is mock_instance
        mock_azureblobstorage.assert_called_once()
        _, kwargs = mock_azureblobstorage.call_args
        assert kwargs["config"].container_name == "custom-container"
        assert kwargs["config"].account_url == "https://my-custom-account.blob.core.windows.net"


def test_create_azure_blob_storage_with_account_name_in(monkeypatch):
    """Tests creating AzureBlobDataStorage with account_name='in'."""
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME_IN", "test-account-in")

    with patch(
        "flowanalyzer.datastorage.datastoragefactory.AzureBlobDataStorage"
    ) as mock_azureblobstorage:
        mock_instance = MagicMock(spec=AzureBlobDataStorage)
        mock_azureblobstorage.return_value = mock_instance

        storage = create_data_storage("az://custom-container/test_blob", account_name="in")

        assert storage is mock_instance
        mock_azureblobstorage.assert_called_once()
        _, kwargs = mock_azureblobstorage.call_args
        assert kwargs["config"].container_name == "custom-container"
        assert kwargs["config"].account_url == "https://test-account-in.blob.core.windows.net"


def test_create_azure_blob_storage_with_account_name_out(monkeypatch):
    """Tests creating AzureBlobDataStorage with account_name='out'."""
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT_NAME_OUT", "test-account-out")

    with patch(
        "flowanalyzer.datastorage.datastoragefactory.AzureBlobDataStorage"
    ) as mock_azureblobstorage:
        mock_instance = MagicMock(spec=AzureBlobDataStorage)
        mock_azureblobstorage.return_value = mock_instance

        storage = create_data_storage("az://custom-container/test_blob", account_name="out")

        assert storage is mock_instance
        mock_azureblobstorage.assert_called_once()
        _, kwargs = mock_azureblobstorage.call_args
        assert kwargs["config"].container_name == "custom-container"
        assert kwargs["config"].account_url == "https://test-account-out.blob.core.windows.net"


def test_create_azure_blob_storage_with_account_name_in_missing_env(monkeypatch):
    """Tests that ValueError is raised when account_name='in' but env var is not set."""
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME_IN", raising=False)

    with pytest.raises(
        ValueError,
        match=r"Environment variable AZURE_STORAGE_ACCOUNT_NAME_IN must be set for Azure Blob "
        r"Storage access for container 'custom-container'.",
    ):
        create_data_storage("az://custom-container/test_blob", account_name="in")


def test_create_azure_blob_storage_with_account_name_out_missing_env(monkeypatch):
    """Tests that ValueError is raised when account_name='out' but env var is not set."""
    monkeypatch.delenv("AZURE_STORAGE_ACCOUNT_NAME_OUT", raising=False)

    with pytest.raises(
        ValueError,
        match=r"Environment variable AZURE_STORAGE_ACCOUNT_NAME_OUT must be set for Azure Blob "
        r"Storage access for container 'custom-container'.",
    ):
        create_data_storage("az://custom-container/test_blob", account_name="out")
