"""
Unit tests for the LocalDataStorage class.

These tests verify the functionality of the LocalDataStorage implementation,
ensuring that file and directory operations on the local file system work as expected.
"""

import logging

import polars as pl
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


# Delta Table Tests


def test_write_delta_initial(local_storage):
    """Tests writing an initial Delta table."""
    delta_path = "test_delta"
    data = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "value": [10.5, 20.3, 15.7],
        }
    )

    logger = logging.getLogger(__name__)
    local_storage.write_delta(delta_path, data, logger=logger)

    assert local_storage.is_dir(delta_path)
    result = local_storage.read_delta(delta_path)
    assert result.shape == data.shape
    assert result.columns == data.columns


def test_write_delta_with_partitioning(local_storage):
    """Tests writing a Delta table with partitioning."""
    delta_path = "partitioned_delta"
    data = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "category": ["A", "B", "A", "B"],
            "value": [10, 20, 30, 40],
        }
    )

    logger = logging.getLogger(__name__)
    local_storage.write_delta(delta_path, data, logger=logger, partition_cols=["category"])

    assert local_storage.is_dir(delta_path)
    result = local_storage.read_delta(delta_path)
    assert result.shape == data.shape


def test_write_delta_merge_upsert(local_storage):
    """Tests merging data into an existing Delta table (upsert)."""
    delta_path = "merge_delta"
    logger = logging.getLogger(__name__)

    # Initial write
    initial_data = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Alice", "Bob", "Charlie"],
            "value": [10, 20, 30],
        }
    )
    local_storage.write_delta(delta_path, initial_data, logger=logger)

    # Merge: update id=1, insert id=4
    merge_data = pl.DataFrame(
        {
            "id": [1, 4],
            "name": ["Alice Updated", "David"],
            "value": [15, 40],
        }
    )

    delta_merge_options = {
        "source_alias": "source",
        "target_alias": "target",
        "predicate": "source.id = target.id",
    }
    local_storage.write_delta(
        delta_path, merge_data, logger=logger, delta_merge_options=delta_merge_options
    )

    result = local_storage.read_delta(delta_path)
    assert result.shape[0] == 4  # 3 initial + 1 new - 0 (1 updated in place)

    # Verify updated value
    alice = result.filter(pl.col("id") == 1)
    assert alice["name"][0] == "Alice Updated"
    assert alice["value"][0] == 15

    # Verify new record
    david = result.filter(pl.col("id") == 4)
    assert david["name"][0] == "David"


def test_write_delta_merge_composite_key(local_storage):
    """Tests merging with a composite key predicate."""
    delta_path = "composite_key_delta"
    logger = logging.getLogger(__name__)

    # Initial write
    initial_data = pl.DataFrame(
        {
            "sensor_id": ["A", "B", "C"],
            "date": ["2026-01-01", "2026-01-01", "2026-01-01"],
            "value": [100, 200, 300],
        }
    )
    local_storage.write_delta(delta_path, initial_data, logger=logger)

    # Merge with composite key
    merge_data = pl.DataFrame(
        {
            "sensor_id": ["A", "D"],
            "date": ["2026-01-01", "2026-01-02"],
            "value": [150, 400],
        }
    )

    delta_merge_options = {
        "source_alias": "source",
        "target_alias": "target",
        "predicate": "source.sensor_id = target.sensor_id AND source.date = target.date",
    }
    local_storage.write_delta(
        delta_path, merge_data, logger=logger, delta_merge_options=delta_merge_options
    )

    result = local_storage.read_delta(delta_path)
    assert result.shape[0] == 4  # 3 initial + 1 new


def test_write_delta_schema_evolution(local_storage):
    """Tests schema evolution when merging Delta tables."""
    delta_path = "schema_evolution_delta"
    logger = logging.getLogger(__name__)

    # Initial write
    initial_data = pl.DataFrame(
        {
            "id": [1, 2],
            "name": ["Alice", "Bob"],
        }
    )
    local_storage.write_delta(delta_path, initial_data, logger=logger)

    # Merge with new column
    merge_data = pl.DataFrame(
        {
            "id": [1, 3],
            "name": ["Alice Updated", "Charlie"],
            "new_column": [100, 300],
        }
    )

    delta_merge_options = {
        "source_alias": "source",
        "target_alias": "target",
        "predicate": "source.id = target.id",
    }
    local_storage.write_delta(
        delta_path,
        merge_data,
        logger=logger,
        delta_merge_options=delta_merge_options,
        allow_schema_evolution=True,
    )

    result = local_storage.read_delta(delta_path)
    assert "new_column" in result.columns
    assert result.shape[0] == 3


def test_write_delta_schema_evolution_requires_merge_options(local_storage):
    """Tests that schema evolution requires delta_merge_options."""
    delta_path = "schema_fail_delta"
    logger = logging.getLogger(__name__)

    data = pl.DataFrame({"id": [1], "name": ["Alice"]})

    with pytest.raises(
        ValueError,
        match="delta_merge_options must be provided when allow_schema_evolution is True",
    ):
        local_storage.write_delta(delta_path, data, logger=logger, allow_schema_evolution=True)


def test_write_delta_merge_options_none(local_storage):
    """Tests that providing None for delta_merge_options raises an error."""
    delta_path = "merge_options_none_delta"
    logger = logging.getLogger(__name__)

    data = pl.DataFrame({"id": [1], "name": ["Alice"]})

    local_storage.write_delta(
        delta_path,
        data,
        logger=logger,
    )

    new_data = pl.DataFrame({"id": [1], "name": ["Alice Updated"]})

    with pytest.raises(
        ValueError,
        match=r"delta_merge_options must be provided when merging into an existing Delta table.",
    ):
        local_storage.write_delta(delta_path, new_data, logger=logger, delta_merge_options=None)


def test_read_delta_nonexistent(local_storage):
    """Tests reading a non-existent Delta table."""
    delta_path = "nonexistent_delta"

    with pytest.raises(Exception, match="Error reading Delta table from path"):
        local_storage.read_delta(delta_path)


def test_write_delta_multiple_merges(local_storage):
    """Tests multiple sequential merge operations."""
    delta_path = "multi_merge_delta"
    logger = logging.getLogger(__name__)

    # Initial write
    data1 = pl.DataFrame({"id": [1, 2], "value": [10, 20]})
    local_storage.write_delta(delta_path, data1, logger=logger)

    # First merge
    data2 = pl.DataFrame({"id": [2, 3], "value": [25, 30]})
    delta_merge_options = {
        "source_alias": "source",
        "target_alias": "target",
        "predicate": "source.id = target.id",
    }
    local_storage.write_delta(
        delta_path, data2, logger=logger, delta_merge_options=delta_merge_options
    )

    # Second merge
    data3 = pl.DataFrame({"id": [1, 4], "value": [15, 40]})
    local_storage.write_delta(
        delta_path, data3, logger=logger, delta_merge_options=delta_merge_options
    )

    result = local_storage.read_delta(delta_path)
    assert result.shape[0] == 4

    # Verify final values
    assert result.filter(pl.col("id") == 1)["value"][0] == 15
    assert result.filter(pl.col("id") == 2)["value"][0] == 25
    assert result.filter(pl.col("id") == 3)["value"][0] == 30
    assert result.filter(pl.col("id") == 4)["value"][0] == 40


def test_delta_helper_methods(local_storage):
    """Tests the helper methods for Delta operations."""
    delta_path = "test_delta"

    # Test _get_delta_full_path
    full_path = local_storage._get_delta_full_path(delta_path)
    assert str(full_path).endswith(delta_path)
    assert full_path.parent.exists()  # Should create parent directories

    # Test _get_delta_kwargs
    kwargs = local_storage._get_delta_kwargs()
    assert kwargs == {}  # Local storage should return empty dict
