"""Tests for flowanalyzer.datasets.core.utils."""

import hashlib
from unittest.mock import MagicMock

import pytest

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.configs import DatasetPipelineConfig
from flowanalyzer.datasets.core.utils import (
    compute_sensor_files_hash,
    get_batch_list,
    get_dataset_config_dict,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_sensor_file(filepath: str, config_type: str = "mux_config") -> EmatSensorDataFile:
    """Create an ``EmatSensorDataFile`` with a mocked storage backend.

    The filename must contain a valid ``<date>_<time>`` component so the
    constructor can parse the timestamp (e.g. ``data_mux_config_20250101_120000_000.hdf5``).
    """
    storage = MagicMock()
    return EmatSensorDataFile(filepath=filepath, storage=storage, config_type=config_type)


# ---------------------------------------------------------------------------
# Tests for compute_sensor_files_hash
# ---------------------------------------------------------------------------


class TestComputeSensorFilesHash:
    """Tests for the ``compute_sensor_files_hash`` function."""

    def test_same_files_different_order_produce_same_hash(self):
        """Identical file sets in different insertion order must yield the same hash."""
        file_a = _make_sensor_file("subdir/data_mux_config_20250101_120000_000.hdf5")
        file_b = _make_sensor_file("subdir/data_mux_config_20250101_130000_000.hdf5")

        hash_ab = compute_sensor_files_hash([file_a, file_b])
        hash_ba = compute_sensor_files_hash([file_b, file_a])

        assert hash_ab == hash_ba

    def test_different_files_produce_different_hash(self):
        """Distinct file sets must produce different hashes."""
        file_a = _make_sensor_file("subdir/data_mux_config_20250101_120000_000.hdf5")
        file_b = _make_sensor_file("subdir/data_mux_config_20250101_130000_000.hdf5")
        file_c = _make_sensor_file("subdir/data_mux_config_20250101_140000_000.hdf5")

        hash_ab = compute_sensor_files_hash([file_a, file_b])
        hash_ac = compute_sensor_files_hash([file_a, file_c])

        assert hash_ab != hash_ac

    def test_hash_uses_full_filepath_not_just_filename(self):
        """Files with the same name but different directories must produce different hashes."""
        file_dir_x = _make_sensor_file("dir_x/data_mux_config_20250101_120000_000.hdf5")
        file_dir_y = _make_sensor_file("dir_y/data_mux_config_20250101_120000_000.hdf5")

        hash_x = compute_sensor_files_hash([file_dir_x])
        hash_y = compute_sensor_files_hash([file_dir_y])

        assert hash_x != hash_y

    def test_hash_is_valid_sha256_hex(self):
        """The returned hash must be a 64-character hex string (SHA-256)."""
        file = _make_sensor_file("data_mux_config_20250101_120000_000.hdf5")
        result = compute_sensor_files_hash([file])

        assert len(result) == 64
        assert all(c in "0123456789abcdef" for c in result)

    def test_hash_matches_manual_computation(self):
        """Verify the hash matches what we'd compute manually."""
        file_a = _make_sensor_file("b/data_mux_config_20250101_130000_000.hdf5")
        file_b = _make_sensor_file("a/data_mux_config_20250101_120000_000.hdf5")

        # Paths are sorted lexicographically (posix-normalised), then joined with newlines
        sorted_paths = sorted([file_a.filepath.as_posix(), file_b.filepath.as_posix()])
        expected = hashlib.sha256("\n".join(sorted_paths).encode()).hexdigest()

        assert compute_sensor_files_hash([file_a, file_b]) == expected

    def test_single_file(self):
        """Hash must work for a single file."""
        file = _make_sensor_file("data_mux_config_20250101_120000_000.hdf5")
        result = compute_sensor_files_hash([file])

        expected = hashlib.sha256(file.filepath.as_posix().encode()).hexdigest()
        assert result == expected

    def test_deterministic_across_calls(self):
        """Repeated calls with the same input must return the same hash."""
        files = [
            _make_sensor_file("data_mux_config_20250101_120000_000.hdf5"),
            _make_sensor_file("data_mux_config_20250101_130000_000.hdf5"),
        ]
        assert compute_sensor_files_hash(files) == compute_sensor_files_hash(files)

    def test_duplicate_files_produce_different_hash_than_single(self):
        """Duplicate files in the list produce a different hash than a single file."""
        file = _make_sensor_file("data_mux_config_20250101_120000_000.hdf5")
        hash_single = compute_sensor_files_hash([file])
        hash_double = compute_sensor_files_hash([file, file])

        assert hash_single != hash_double


# ---------------------------------------------------------------------------
# Tests for get_dataset_config_dict
# ---------------------------------------------------------------------------


class TestGetDatasetConfigDict:
    """Tests for the ``get_dataset_config_dict`` function."""

    @pytest.fixture
    def default_pipeline_config(self) -> DatasetPipelineConfig:
        """A ``DatasetPipelineConfig`` with default settings."""
        return DatasetPipelineConfig(dataset_name="test_dataset")

    @pytest.fixture
    def sensor_files(self) -> list[EmatSensorDataFile]:
        """A small list of mock sensor files."""
        return [
            _make_sensor_file("well/data_mux_config_20250101_120000_000.hdf5"),
            _make_sensor_file("well/data_mux_config_20250101_130000_000.hdf5"),
        ]

    def test_includes_sensor_files_hash(self, sensor_files, default_pipeline_config):
        """The returned dict must contain a ``sensor_files_hash`` key."""
        result = get_dataset_config_dict(sensor_files, default_pipeline_config)
        assert "sensor_files_hash" in result

    def test_sensor_files_hash_is_valid_sha256(self, sensor_files, default_pipeline_config):
        """The ``sensor_files_hash`` value must be a valid SHA-256 hex digest."""
        result = get_dataset_config_dict(sensor_files, default_pipeline_config)
        hash_value = result["sensor_files_hash"]

        assert len(hash_value) == 64
        assert all(c in "0123456789abcdef" for c in hash_value)

    def test_sensor_files_hash_matches_compute_function(
        self, sensor_files, default_pipeline_config
    ):
        """The hash in the config dict must match ``compute_sensor_files_hash`` output."""
        result = get_dataset_config_dict(sensor_files, default_pipeline_config)
        expected = compute_sensor_files_hash(sensor_files)

        assert result["sensor_files_hash"] == expected

    def test_includes_filter_str(self, sensor_files, default_pipeline_config):
        """The returned dict must contain the ``filter_str`` from the first sensor file."""
        result = get_dataset_config_dict(sensor_files, default_pipeline_config)
        assert result["filter_str"] == "mux_config"

    def test_includes_file_extension(self, sensor_files, default_pipeline_config):
        """The returned dict must contain the ``file_extension`` from the first sensor file."""
        result = get_dataset_config_dict(sensor_files, default_pipeline_config)
        assert result["file_extension"] == ".hdf5"

    def test_includes_pipeline_config_keys(self, sensor_files, default_pipeline_config):
        """The returned dict must contain all keys from ``DatasetPipelineConfig.to_dict()``."""
        pipeline_keys = default_pipeline_config.to_dict().keys()
        result = get_dataset_config_dict(sensor_files, default_pipeline_config)

        for key in pipeline_keys:
            assert key in result, f"Missing key from pipeline config: {key}"

    def test_different_files_produce_different_hash_in_config(self, default_pipeline_config):
        """Different sensor file sets must produce different ``sensor_files_hash`` values."""
        files_a = [_make_sensor_file("well/data_mux_config_20250101_120000_000.hdf5")]
        files_b = [_make_sensor_file("well/data_mux_config_20250101_140000_000.hdf5")]

        config_a = get_dataset_config_dict(files_a, default_pipeline_config)
        config_b = get_dataset_config_dict(files_b, default_pipeline_config)

        assert config_a["sensor_files_hash"] != config_b["sensor_files_hash"]

    def test_same_files_same_config_produce_identical_dict(
        self, sensor_files, default_pipeline_config
    ):
        """Repeated calls with the same inputs must return equal dicts."""
        result_1 = get_dataset_config_dict(sensor_files, default_pipeline_config)
        result_2 = get_dataset_config_dict(sensor_files, default_pipeline_config)

        assert result_1 == result_2


# ---------------------------------------------------------------------------
# Tests for get_batch_list
# ---------------------------------------------------------------------------


class TestGetBatchList:
    """Tests for the ``get_batch_list`` function."""

    def test_exact_split(self):
        """Items split evenly into batches."""
        assert get_batch_list([1, 2, 3, 4], 2) == [[1, 2], [3, 4]]

    def test_remainder_batch(self):
        """Last batch contains remaining items when count is not evenly divisible."""
        assert get_batch_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]

    def test_single_batch(self):
        """Batch size larger than list returns a single batch."""
        assert get_batch_list([1, 2, 3], 10) == [[1, 2, 3]]

    def test_batch_size_one(self):
        """Batch size of one returns each item in its own batch."""
        assert get_batch_list([1, 2, 3], 1) == [[1], [2], [3]]

    def test_empty_list(self):
        """Empty input returns an empty list of batches."""
        assert get_batch_list([], 5) == []
