"""
Unit tests for the LocalDataStorage class.

These tests verify the functionality of the LocalDataStorage implementation,
ensuring that file and directory operations on the local file system work as expected.
"""

import pytest

from flowanalyzer.datastorage.localdatastorage import LocalDataStorage


@pytest.fixture
def local_storage(tmp_path):
    """
    Fixture to create a LocalDataStorage instance with a temporary base path.
    """
    return LocalDataStorage(base_path=tmp_path)


def test_exists_file(local_storage):
    """Tests the exists method for a file."""
    file_path = "test_file.txt"
    (local_storage.base_path / file_path).write_text("test content")
    assert local_storage.exists(file_path)
    assert not local_storage.exists("non_existent_file.txt")


def test_exists_directory(local_storage):
    """Tests the exists method for a directory."""
    dir_path = "test_dir"
    (local_storage.base_path / dir_path).mkdir()
    assert local_storage.exists(dir_path)


def test_is_file(local_storage):
    """Tests the is_file method."""
    file_path = "test_file.txt"
    (local_storage.base_path / file_path).write_text("test content")
    assert local_storage.is_file(file_path)
    assert not local_storage.is_file("test_dir")


def test_is_dir(local_storage):
    """Tests the is_dir method."""
    dir_path = "test_dir"
    (local_storage.base_path / dir_path).mkdir()
    assert local_storage.is_dir(dir_path)
    assert not local_storage.is_dir("test_file.txt")


def test_put_and_get_file(local_storage):
    """Tests writing and reading a file."""
    file_path = "test_file.txt"
    data = b"test data"
    local_storage.put(file_path, data)
    with local_storage.get(file_path) as file:
        assert file.read() == data


def test_delete_file(local_storage):
    """Tests deleting a file."""
    file_path = "test_file.txt"
    (local_storage.base_path / file_path).write_text("test content")
    assert local_storage.exists(file_path)
    local_storage.delete(file_path)
    assert not local_storage.exists(file_path)


def test_delete_empty_directory(local_storage):
    """Tests deleting an empty directory."""
    dir_path = "test_dir"
    (local_storage.base_path / dir_path).mkdir()
    assert local_storage.exists(dir_path)
    local_storage.delete(dir_path)
    assert not local_storage.exists(dir_path)


def test_delete_non_empty_directory_without_recursive(local_storage):
    """Tests deleting a non-empty directory without recursion (should raise OSError)."""
    dir_path = "test_dir"
    (local_storage.base_path / dir_path).mkdir()
    (local_storage.base_path / dir_path / "test_file.txt").write_text("test")
    with pytest.raises(
        OSError,
        match=rf"Directory is not empty: {dir_path} \(local\). Use recursive=True to delete.",
    ):
        local_storage.delete(dir_path)
    assert local_storage.exists(dir_path)


def test_delete_non_empty_directory_with_recursive(local_storage):
    """Tests deleting a non-empty directory with recursion."""
    dir_path = "test_dir"
    (local_storage.base_path / dir_path).mkdir()
    (local_storage.base_path / dir_path / "test_file.txt").write_text("test")
    assert local_storage.exists(dir_path)
    local_storage.delete(dir_path, recursive=True)
    assert not local_storage.exists(dir_path)


def test_list_directory(local_storage):
    """Tests listing the contents of a directory (non-recursive)."""
    (local_storage.base_path / "dir1").mkdir()
    (local_storage.base_path / "file1.txt").write_text("test")
    (local_storage.base_path / "dir2").mkdir()
    assert sorted(local_storage.ls()) == sorted(["dir1", "file1.txt", "dir2"])


def test_list_recursive_directory(local_storage):
    """Tests listing the contents of a directory recursively."""
    dir1 = local_storage.base_path / "dir1"
    dir1.mkdir()
    subdir = dir1 / "subdir"
    subdir.mkdir(parents=True)
    file1 = dir1 / "file1.txt"
    file1.write_text("test")
    file2 = local_storage.base_path / "file2.txt"
    file2.write_text("test")
    expected = sorted(
        [
            str(dir1.relative_to(local_storage.base_path)),
            str(file1.relative_to(local_storage.base_path)),
            str(subdir.relative_to(local_storage.base_path)),
            str(file2.relative_to(local_storage.base_path)),
        ]
    )
    assert sorted(local_storage.ls(recursive=True)) == expected


def test_mkdir(local_storage):
    """Tests creating a new directory."""
    new_dir = "new_dir"
    local_storage.mkdir(new_dir)
    assert (local_storage.base_path / new_dir).is_dir()


def test_mkdir_parents(local_storage):
    """Tests creating a new directory with parent directories."""
    new_dir = "parent/child"
    local_storage.mkdir(new_dir, parents=True)
    assert (local_storage.base_path / "parent" / "child").is_dir()


def test_mkdir_exists_ok(local_storage):
    """Tests creating a directory that already exists with exist_ok=True."""
    new_dir = "existing_dir"
    (local_storage.base_path / new_dir).mkdir()
    local_storage.mkdir(new_dir, exist_ok=True)
    assert (local_storage.base_path / new_dir).is_dir()


def test_get_metadata_local(local_storage):
    """Tests getting metadata for a local file (should return empty dict)."""
    file_path = "test_file.txt"
    (local_storage.base_path / file_path).write_text("test content")
    metadata = local_storage.get_metadata(file_path)
    assert metadata == {}


def test_set_metadata_local(local_storage):
    """Tests setting metadata for a local file (should be a no-op)."""
    file_path = "test_file.txt"
    (local_storage.base_path / file_path).write_text("test content")
    metadata = {"key": "value"}
    local_storage.set_metadata(file_path, metadata)
    retrieved_metadata = local_storage.get_metadata(file_path)
    assert retrieved_metadata == {}


def test_move_local(local_storage):
    """Tests moving a file within the local storage."""
    source_file = "source.txt"
    dest_file = "dest.txt"
    (local_storage.base_path / source_file).write_text("content")
    local_storage.move(source_file, dest_file)
    assert not (local_storage.base_path / source_file).exists()
    assert (local_storage.base_path / dest_file).read_text() == "content"


def test_move_local_to_subdir(local_storage):
    """Tests moving a file to a subdirectory within the local storage."""
    source_file = "source.txt"
    dest_dir = "subdir"
    (local_storage.base_path / source_file).write_text("content")
    (local_storage.base_path / dest_dir).mkdir()
    local_storage.move(source_file, f"{dest_dir}/{source_file}")
    assert not (local_storage.base_path / source_file).exists()
    assert (local_storage.base_path / dest_dir / source_file).read_text() == "content"
