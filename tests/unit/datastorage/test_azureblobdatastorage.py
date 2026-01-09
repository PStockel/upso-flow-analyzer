"""
Unit tests for the AzureBlobDataStorage class.

These tests mock the Azure Blob Storage SDK to verify the functionality
of the AzureBlobDataStorage implementation without making actual
network calls.
"""

from unittest.mock import MagicMock

import pytest
from azure.core.exceptions import ResourceNotFoundError
from azure.storage.blob import StorageStreamDownloader

from flowanalyzer.datastorage.azureblobdatastorage import AzureBlobConfig, AzureBlobDataStorage


def set_blob_client_side_effect(mock_container_client: MagicMock, blob_client_map: dict):
    """
    Sets the side effect for get_blob_client to return the correct mock based on blob name.
    Args:
        mock_container_client: The mocked container client.
        blob_client_map: Dict mapping blob names to mock blob clients.
    """

    def mock_get_blob_client(name):
        return blob_client_map.get(name, MagicMock(name=name))

    mock_container_client.get_blob_client.side_effect = mock_get_blob_client
    return mock_container_client


def set_copy_status(mock_blob_client: MagicMock, copy_status: str = "success"):
    """
    Helper function to set the copy status of a mock blob client.
    """
    mock_copy = MagicMock()
    mock_copy.status = copy_status
    mock_properties = MagicMock()
    mock_properties.copy = mock_copy
    mock_blob_client.get_blob_properties.return_value = mock_properties
    mock_blob_client.get_blob_properties.side_effect = lambda *args, **kwargs: mock_properties
    mock_blob_client.start_copy_from_url.return_value = MagicMock(copy={"copy_status": copy_status})

    return mock_blob_client


def create_mock_blob_client(name: str = "test_blob", exists: bool = True):
    """
    Fixture to create a mock blob client with standard values.
    """
    mock_blob_client = MagicMock(name=name)
    mock_blob_client.name = name
    mock_blob_client.url = f"https://test_account.blob.core.windows.net/test-container/{name}"
    mock_blob_client.exists.return_value = exists
    return mock_blob_client


@pytest.fixture
def mock_container_client():
    """
    Fixture to create a mock ContainerClient that accepts exist_ok.
    """
    mock_container_client = MagicMock()
    mock_container_client.create_container = MagicMock(return_value=None)
    mock_container_client.get_blob_client = create_mock_blob_client()
    return mock_container_client


@pytest.fixture
def mock_blob_service_client(mock_container_client):
    """
    Fixture to create a mock BlobServiceClient.
    """
    mock_blob_service_client = MagicMock()
    mock_blob_service_client.get_container_client = MagicMock(return_value=mock_container_client)
    return mock_blob_service_client


@pytest.fixture
def mock_credential():
    """
    Fixture to create a mock Azure credential.
    """
    return MagicMock()


@pytest.fixture
def azure_config(mock_blob_service_client, mock_credential):
    """
    Fixture to create an AzureBlobConfig instance with mock clients.
    """
    return AzureBlobConfig(
        container_name="test-container",
        blob_service_client=mock_blob_service_client,
        credential=mock_credential,
        account_url="https://test-account.blob.core.windows.net",
    )


@pytest.fixture
def azure_storage(azure_config):
    """
    Fixture to create an AzureBlobDataStorage instance with mock clients.
    """
    storage = AzureBlobDataStorage(azure_config)
    return storage


def test_azure_exists_blob_found(azure_storage, mock_container_client):
    """Tests the exists method when a blob is found."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    mock_blob_client.exists.return_value = True
    assert azure_storage.exists("test_blob")
    mock_blob_client.exists.assert_called_once()


def test_azure_exists_blob_not_found(azure_storage, mock_container_client):
    """Tests the exists method when a blob is not found."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    mock_blob_client.exists.return_value = False
    assert not azure_storage.exists("test_blob")
    mock_blob_client.exists.assert_called_once()


def test_azure_is_file(azure_storage, mock_container_client):
    """Tests the is_file method (should return same as exists for blobs)."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    mock_blob_client.exists.return_value = True
    assert azure_storage.is_file("test_blob")
    mock_blob_client.exists.assert_called_once()


def test_azure_is_dir_blob_exists_with_prefix(azure_storage, mock_container_client):
    """Tests the is_dir method when blobs exist with the given prefix."""
    mock_container_client.list_blobs.return_value = [MagicMock(name="test_dir/")]
    assert azure_storage.is_dir("test_dir")
    mock_container_client.list_blobs.assert_called_once_with(name_starts_with="test_dir/")


def test_azure_is_dir_no_blob_with_prefix(azure_storage, mock_container_client):
    """Tests the is_dir method when no blobs exist with the given prefix."""
    mock_container_client.list_blobs.return_value = []
    assert not azure_storage.is_dir("test_dir")
    mock_container_client.list_blobs.assert_called_once_with(name_starts_with="test_dir/")


def test_azure_get_blob_found(azure_storage, mock_container_client):
    """Tests the get method when a blob is found."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    mock_downloaded_blob = MagicMock(spec=StorageStreamDownloader)
    mock_downloaded_blob.readall.return_value = b"test data"
    mock_blob_client.download_blob.return_value = mock_downloaded_blob
    result = azure_storage.get("test_blob")
    assert result.read() == b"test data"
    mock_blob_client.download_blob.assert_called_once()


def test_azure_get_blob_not_found(azure_storage, mock_container_client):
    """Tests the get method when a blob is not found (should raise FileNotFoundError)."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    mock_blob_client.download_blob.side_effect = ResourceNotFoundError("Blob not found")
    with pytest.raises(
        FileNotFoundError, match=r"Blob not found: test_blob \(Azure Blob Storage\)"
    ):
        azure_storage.get("test_blob")
    mock_blob_client.download_blob.assert_called_once()


def test_azure_put_blob(azure_storage, mock_container_client):
    """Tests the put method."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    data = b"test data"
    azure_storage.put("test_blob", data)
    mock_blob_client.upload_blob.assert_called_once_with(data, overwrite=True)


def test_azure_delete_blob(azure_storage, mock_container_client):
    """Tests the delete method for a single blob."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    azure_storage.delete("test_blob")
    mock_blob_client.delete_blob.assert_called_once()


def test_azure_delete_blob_not_found(azure_storage, mock_container_client):
    """Tests the delete method for a non-existent blob (should not raise error)."""
    mock_blob_client = mock_container_client.get_blob_client("non_existent_blob")
    mock_blob_client.delete_blob.side_effect = ResourceNotFoundError("Blob not found")
    azure_storage.delete("non_existent_blob")  # Should not raise an error


def test_azure_delete_directory_recursive(azure_storage, mock_container_client):
    """Tests the delete method with recursive=True for a 'directory' (prefix)."""

    blob1 = MagicMock()
    blob1.name = "test_dir/file1.txt"
    blob2 = MagicMock()
    blob2.name = "test_dir/subdir/file2.txt"
    mock_container_client.list_blobs.return_value = [blob1, blob2]

    # Dictionary to store and return the same mock for each blob name
    blob_client_mocks = {}

    def make_blob_client(name):
        if name not in blob_client_mocks:
            mock_blob = MagicMock()
            mock_blob.name = name
            blob_client_mocks[name] = mock_blob
        return blob_client_mocks[name]

    mock_container_client.get_blob_client = MagicMock(side_effect=make_blob_client)

    mock_blob_client1 = mock_container_client.get_blob_client("test_dir/file1.txt")
    mock_blob_client2 = mock_container_client.get_blob_client("test_dir/subdir/file2.txt")

    azure_storage.delete("test_dir", recursive=True)

    mock_blob_client1.delete_blob.assert_called_once()
    mock_blob_client2.delete_blob.assert_called_once()


def test_azure_list_directory(azure_storage, mock_container_client):
    """Tests listing blobs and 'subdirectories' directly under a prefix."""

    blob1 = MagicMock()
    blob1.name = "test_dir/file1.txt"
    blob2 = MagicMock()
    blob2.name = "test_dir/subdir/file2.txt"
    blob3 = MagicMock()
    blob3.name = "another_file.txt"
    all_blobs = [blob1, blob2, blob3]

    def list_blobs_side_effect(name_starts_with=None, **kwargs):
        return [blob for blob in all_blobs if blob.name.startswith(name_starts_with)]

    mock_container_client.list_blobs.side_effect = list_blobs_side_effect

    assert sorted(azure_storage.ls("test_dir")) == sorted(["file1.txt", "subdir"])
    mock_container_client.list_blobs.assert_called_once_with(name_starts_with="test_dir/")


def test_azure_list_recursive_directory(azure_storage, mock_container_client):
    """Tests listing all blobs under a prefix recursively."""
    blob1 = MagicMock()
    blob1.name = "test_dir/file1.txt"
    blob2 = MagicMock()
    blob2.name = "test_dir/subdir/file2.txt"
    blob3 = MagicMock()
    blob3.name = "another_file.txt"
    all_blobs = [blob1, blob2, blob3]

    def list_blobs_side_effect(name_starts_with=None, **kwargs):
        return [blob for blob in all_blobs if blob.name.startswith(name_starts_with)]

    mock_container_client.list_blobs.side_effect = list_blobs_side_effect

    assert sorted(azure_storage.ls("test_dir", recursive=True)) == sorted(
        ["test_dir/file1.txt", "test_dir/subdir/file2.txt"]
    )
    mock_container_client.list_blobs.assert_called_once_with(name_starts_with="test_dir/")


def test_azure_mkdir(azure_storage, mock_container_client):
    """Tests creating a 'directory' (a zero-byte blob with a trailing slash)."""
    mock_blob_client = MagicMock()
    mock_blob_client.name = "test_dir"
    mock_blob_client.exists.return_value = False
    mock_container_client.get_blob_client.return_value = mock_blob_client

    azure_storage.mkdir("test_dir")
    mock_blob_client.upload_blob.assert_called_once_with(b"", overwrite=True)


def test_azure_get_metadata(azure_storage, mock_container_client):
    """Tests getting metadata for a blob."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    mock_properties = MagicMock(metadata={"key": "value"})
    mock_blob_client.get_blob_properties.return_value = mock_properties
    metadata = azure_storage.get_metadata("test_blob")
    assert metadata == {"key": "value"}
    mock_blob_client.get_blob_properties.assert_called_once()


def test_azure_set_metadata(azure_storage, mock_container_client):
    """Tests setting metadata for a blob."""
    mock_blob_client = mock_container_client.get_blob_client("test_blob")
    metadata = {"new_key": "new_value"}
    azure_storage.set_metadata("test_blob", metadata)
    mock_blob_client.set_blob_metadata.assert_called_once_with(metadata)


def test_azure_move_blob_within_storage(azure_storage, mock_container_client):
    """Tests moving a blob within the same Azure Blob Storage account and container."""
    mock_source_blob_client = create_mock_blob_client("source_blob")
    mock_dest_blob_client = create_mock_blob_client("dest_blob")
    mock_dest_blob_client = set_copy_status(mock_dest_blob_client, copy_status="success")

    mock_container_client = set_blob_client_side_effect(
        mock_container_client,
        {
            "source_blob": mock_source_blob_client,
            "dest_blob": mock_dest_blob_client,
        },
    )

    azure_storage.move("source_blob", "dest_blob")

    mock_dest_blob_client.start_copy_from_url.assert_called_once_with(
        "https://test_account.blob.core.windows.net/test-container/source_blob"
    )
    mock_source_blob_client.delete_blob.assert_called_once()


def test_azure_move_blob_copy_fails(azure_storage, mock_container_client):
    """Tests moving a blob when the copy operation fails."""

    mock_source_blob_client = create_mock_blob_client("source_blob")
    mock_dest_blob_client = create_mock_blob_client("dest_blob")
    mock_dest_blob_client = set_copy_status(mock_dest_blob_client, copy_status="failed")

    mock_container_client = set_blob_client_side_effect(
        mock_container_client,
        {
            "source_blob": mock_source_blob_client,
            "dest_blob": mock_dest_blob_client,
        },
    )
    with pytest.raises(
        Exception,
        match=r"Error copying 'source_blob' to 'dest_blob' \(Azure Blob Storage\): "
        r"Copy status: failed",
    ):
        azure_storage.move("source_blob", "dest_blob")
    mock_source_blob_client.delete_blob.assert_not_called()  # Should not delete if copy fails


def test_azure_move_blob_source_not_found(azure_storage, mock_container_client):
    """Tests moving a blob when the source blob is not found."""
    mock_source_blob_client = create_mock_blob_client("source_blob", exists=False)
    mock_source_blob_client.download_blob.side_effect = ResourceNotFoundError(
        "Source Blob not found"
    )
    mock_dest_blob_client = create_mock_blob_client("dest_blob", exists=False)

    mock_dest_blob_client.start_copy_from_url.side_effect = ResourceNotFoundError(
        "Source Blob not found"
    )

    mock_container_client = set_blob_client_side_effect(
        mock_container_client,
        {
            "source_blob": mock_source_blob_client,
            "dest_blob": mock_dest_blob_client,
        },
    )
    with pytest.raises(
        FileNotFoundError, match=r"Source blob not found: source_blob \(Azure Blob Storage\)"
    ):
        azure_storage.move("source_blob", "dest_blob")
