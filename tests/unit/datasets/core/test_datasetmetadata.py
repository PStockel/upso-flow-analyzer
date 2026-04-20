"""Unit tests for dataset metadata versioning."""

import json
import logging
from pathlib import Path

import polars as pl
import pytest

from flowanalyzer.datasets.core.datasetmetadata import (
    DatasetMetadata,
    _get_latest_version,
    build_version_dir,
    load_dataset_metadata,
    load_or_create_dataset_metadata,
    save_dataset_metadata,
)
from flowanalyzer.utils.filenames import Filenames


@pytest.fixture
def sample_config():
    """Sample dataset configuration dictionary."""
    return {
        "dataset_name": "test_dataset",
        "filter_str": "04F",
        "file_extension": ".hdf5",
        "interpolation_type": "nearest",
    }


@pytest.fixture
def different_config():
    """Different dataset configuration to test incompatibility."""
    return {
        "dataset_name": "test_dataset",
        "filter_str": "08F",
        "file_extension": ".hdf5",
        "interpolation_type": "linear",
    }


@pytest.fixture
def logger():
    """Test logger."""
    return logging.getLogger("test_datasetmetadata")


class TestBuildVersionDir:
    """Tests for build_version_dir helper."""

    def test_version_zero(self):
        assert build_version_dir(0) == "v0"

    def test_version_positive(self):
        assert build_version_dir(1) == "v1"
        assert build_version_dir(42) == "v42"

    def test_negative_version_raises_value_error(self):
        with pytest.raises(ValueError, match="non-negative"):
            build_version_dir(-1)


class TestGetLatestVersion:
    """Tests for _get_latest_version helper."""

    def test_no_dataset_directory(self, tmp_output_storage):
        result = _get_latest_version(tmp_output_storage, "nonexistent")
        assert result is None

    def test_empty_dataset_directory(self, tmp_output_storage):
        base = Path(tmp_output_storage.base_path) / "my_dataset"
        base.mkdir(parents=True)
        result = _get_latest_version(tmp_output_storage, "my_dataset")
        assert result is None

    def test_single_version(self, tmp_output_storage):
        base = Path(tmp_output_storage.base_path) / "my_dataset" / "v0"
        base.mkdir(parents=True)
        result = _get_latest_version(tmp_output_storage, "my_dataset")
        assert result == 0

    def test_multiple_versions(self, tmp_output_storage):
        for v in [0, 1, 3]:
            (Path(tmp_output_storage.base_path) / "my_dataset" / f"v{v}").mkdir(parents=True)
        result = _get_latest_version(tmp_output_storage, "my_dataset")
        assert result == 3

    def test_ignores_non_version_directories(self, tmp_output_storage):
        base = Path(tmp_output_storage.base_path) / "my_dataset"
        (base / "v0").mkdir(parents=True)
        (base / "train").mkdir(parents=True)
        (base / "metadata.json").write_text("{}")
        result = _get_latest_version(tmp_output_storage, "my_dataset")
        assert result == 0


class TestDatasetMetadataVersionField:
    """Tests for DatasetMetadata version handling."""

    def test_default_version_is_zero(self, sample_config):
        metadata = DatasetMetadata(name="test", config=sample_config, sub_dir="train")
        assert metadata.version == 0

    def test_explicit_version(self, sample_config):
        metadata = DatasetMetadata(name="test", config=sample_config, sub_dir="train", version=3)
        assert metadata.version == 3

    def test_negative_version_raises_value_error(self, sample_config):
        with pytest.raises(ValueError, match="non-negative"):
            DatasetMetadata(name="test", config=sample_config, sub_dir="train", version=-1)

    def test_to_dict_includes_version(self, sample_config):
        metadata = DatasetMetadata(name="test", config=sample_config, sub_dir="train", version=2)
        result = metadata.to_dict(minimal=False)
        assert result["version"] == 2

    def test_to_dict_minimal_includes_version(self, sample_config):
        metadata = DatasetMetadata(name="test", config=sample_config, sub_dir="train", version=2)
        result = metadata.to_dict(minimal=True)
        assert result["version"] == 2

    def test_from_dict_with_version(self, sample_config):
        data = {
            "name": "test",
            "version": 5,
            "config": sample_config,
            "sub_dir": "train",
            "logged_bscans": [],
            "contained_runs": [],
        }
        metadata = DatasetMetadata.from_dict(data)
        assert metadata.version == 5

    def test_from_dict_without_version_defaults_to_zero(self, sample_config):
        """Backward compatibility: old metadata dicts without version default to 0."""
        data = {
            "name": "test",
            "config": sample_config,
            "sub_dir": "train",
            "logged_bscans": [],
            "contained_runs": [],
        }
        metadata = DatasetMetadata.from_dict(data)
        assert metadata.version == 0


class TestSaveDatasetMetadata:
    """Tests for save_dataset_metadata with versioned paths."""

    def test_save_creates_versioned_paths(self, tmp_output_storage, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        # Check versioned subset path
        subset_path = Path(
            tmp_output_storage.base_path,
            "my_dataset",
            "v0",
            "train",
            Filenames.dataset_metadata,
        )
        assert subset_path.exists()

        # Check versioned root path
        root_path = Path(
            tmp_output_storage.base_path,
            "my_dataset",
            "v0",
            Filenames.dataset_metadata,
        )
        assert root_path.exists()

    def test_save_version_in_metadata_content(self, tmp_output_storage, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=3
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        root_path = Path(
            tmp_output_storage.base_path,
            "my_dataset",
            "v3",
            Filenames.dataset_metadata,
        )
        with open(root_path) as f:
            stored = json.load(f)
        assert stored["version"] == 3


class TestLogDataset:
    """Tests for DatasetMetadata.log_dataset with versioned paths."""

    def test_log_dataset_creates_versioned_paths(self, tmp_output_storage, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="test", version=1
        )
        metadata.log_dataset(tmp_output_storage)

        subset_path = Path(
            tmp_output_storage.base_path,
            "my_dataset",
            "v1",
            "test",
            Filenames.dataset_metadata,
        )
        assert subset_path.exists()

        root_path = Path(
            tmp_output_storage.base_path,
            "my_dataset",
            "v1",
            Filenames.dataset_metadata,
        )
        assert root_path.exists()


class TestLoadDatasetMetadata:
    """Tests for load_dataset_metadata with versioned paths."""

    def test_load_with_sub_dir(self, tmp_output_storage, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        loaded = load_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            version=0,
            sub_dir="train",
        )
        assert loaded.name == "my_dataset"
        assert loaded.version == 0
        assert loaded.sub_dir == "train"
        assert loaded.config == sample_config

    def test_load_global_metadata(self, tmp_output_storage, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=2
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        loaded = load_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            version=2,
            sub_dir=None,
        )
        assert loaded.name == "my_dataset"
        assert loaded.version == 2

    def test_load_nonexistent_raises_file_not_found(self, tmp_output_storage):
        with pytest.raises(FileNotFoundError, match="v99"):
            load_dataset_metadata(
                dataset_storage=tmp_output_storage,
                name="nonexistent",
                version=99,
                sub_dir="train",
            )

    def test_load_wrong_version_raises_file_not_found(self, tmp_output_storage, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        with pytest.raises(FileNotFoundError, match="v1"):
            load_dataset_metadata(
                dataset_storage=tmp_output_storage,
                name="my_dataset",
                version=1,
                sub_dir="train",
            )


class TestLoadOrCreateExplicitVersion:
    """Tests for load_or_create_dataset_metadata with explicit version."""

    def test_create_new_dataset_explicit_v0(self, tmp_output_storage, sample_config, logger):
        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="new_dataset",
            sub_dir="train",
            config=sample_config,
            logger=logger,
            version=0,
        )
        assert result.name == "new_dataset"
        assert result.version == 0
        assert result.config == sample_config

    def test_load_existing_compatible_metadata(self, tmp_output_storage, sample_config, logger):
        metadata = DatasetMetadata(
            name="my_dataset",
            config=sample_config,
            sub_dir="train",
            version=1,
            logged_bscans=pl.DataFrame({"timestamp": [100, 200]}),
            contained_runs={"run1"},
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="train",
            config=sample_config,
            logger=logger,
            version=1,
        )
        assert result.version == 1
        assert len(result.logged_bscans) == 2
        assert "run1" in result.contained_runs

    def test_incompatible_config_raises_value_error(
        self, tmp_output_storage, sample_config, different_config, logger
    ):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        with pytest.raises(ValueError, match="does not match"):
            load_or_create_dataset_metadata(
                dataset_storage=tmp_output_storage,
                name="my_dataset",
                sub_dir="train",
                config=different_config,
                logger=logger,
                version=0,
            )

    def test_global_metadata_compatible_creates_new_subset(
        self, tmp_output_storage, sample_config, logger
    ):
        """When only global metadata exists, creates new subset metadata."""
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="test",
            config=sample_config,
            logger=logger,
            version=0,
        )
        assert result.version == 0
        assert result.sub_dir == "test"
        assert result.logged_bscans.is_empty()


class TestLoadOrCreateAutoVersion:
    """Tests for load_or_create_dataset_metadata with auto-increment (version=None)."""

    def test_no_existing_versions_creates_v0(self, tmp_output_storage, sample_config, logger):
        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="new_dataset",
            sub_dir="train",
            config=sample_config,
            logger=logger,
            version=None,
        )
        assert result.version == 0

    def test_compatible_config_reuses_latest_version(
        self, tmp_output_storage, sample_config, logger
    ):
        metadata = DatasetMetadata(
            name="my_dataset",
            config=sample_config,
            sub_dir="train",
            version=0,
            logged_bscans=pl.DataFrame({"timestamp": [100]}),
            contained_runs={"run1"},
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="train",
            config=sample_config,
            logger=logger,
            version=None,
        )
        assert result.version == 0
        assert len(result.logged_bscans) == 1

    def test_incompatible_config_auto_increments(
        self, tmp_output_storage, sample_config, different_config, logger
    ):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="train",
            config=different_config,
            logger=logger,
            version=None,
        )
        assert result.version == 1
        assert result.config == different_config
        assert result.logged_bscans.is_empty()

    def test_auto_increment_from_global_metadata(
        self, tmp_output_storage, sample_config, different_config, logger
    ):
        """Global metadata exists but is incompatible → auto-increment."""
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=0
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        # Load for a different subset that doesn't exist, with incompatible config
        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="test",
            config=different_config,
            logger=logger,
            version=None,
        )
        assert result.version == 1

    def test_compatible_global_metadata_reuses_version(
        self, tmp_output_storage, sample_config, logger
    ):
        """Global metadata exists and is compatible → reuse version for new subset."""
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=2
        )
        save_dataset_metadata(metadata, tmp_output_storage)

        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="val",
            config=sample_config,
            logger=logger,
            version=None,
        )
        assert result.version == 2
        assert result.sub_dir == "val"

    def test_multiple_version_increments(
        self, tmp_output_storage, sample_config, different_config, logger
    ):
        """Auto-increment works across multiple versions."""
        # Create v0
        v0 = DatasetMetadata(name="my_dataset", config=sample_config, sub_dir="train", version=0)
        save_dataset_metadata(v0, tmp_output_storage)

        # Create v1 with different config
        v1 = DatasetMetadata(name="my_dataset", config=different_config, sub_dir="train", version=1)
        save_dataset_metadata(v1, tmp_output_storage)

        # Auto-increment should create v2 with yet another config
        third_config = {"dataset_name": "test_dataset", "filter_str": "12F"}
        result = load_or_create_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="my_dataset",
            sub_dir="train",
            config=third_config,
            logger=logger,
            version=None,
        )
        assert result.version == 2


class TestRoundTrip:
    """Integration-style tests: save then load."""

    def test_save_and_load_round_trip(self, tmp_output_storage, sample_config):
        original = DatasetMetadata(
            name="roundtrip",
            config=sample_config,
            sub_dir="train",
            version=5,
            logged_bscans=pl.DataFrame({"timestamp": [100, 200, 300]}),
            contained_runs={"run_a", "run_b"},
        )
        save_dataset_metadata(original, tmp_output_storage)

        loaded = load_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="roundtrip",
            version=5,
            sub_dir="train",
        )

        assert loaded.name == original.name
        assert loaded.version == original.version
        assert loaded.sub_dir == original.sub_dir
        assert loaded.config == original.config
        assert len(loaded.logged_bscans) == len(original.logged_bscans)
        assert loaded.contained_runs == original.contained_runs


class TestVersionedDataPath:
    """Tests for DatasetMetadata.versioned_data_path()."""

    def test_versioned_data_path_without_parts(self, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="train", version=2
        )
        assert metadata.versioned_data_path() == Path("my_dataset", "v2", "train")

    def test_versioned_data_path_with_single_part(self, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="test", version=1
        )
        assert metadata.versioned_data_path("iq_cleaned") == Path(
            "my_dataset", "v1", "test", "iq_cleaned"
        )

    def test_versioned_data_path_with_multiple_parts(self, sample_config):
        metadata = DatasetMetadata(
            name="my_dataset", config=sample_config, sub_dir="test", version=0
        )
        assert metadata.versioned_data_path("cleaned_reference", "data.csv") == Path(
            "my_dataset", "v0", "test", "cleaned_reference", "data.csv"
        )


class TestLogDatasetAndSaveParity:
    """Test that log_dataset and save_dataset_metadata produce identical output."""

    def test_log_dataset_matches_save_dataset_metadata(self, tmp_output_storage, sample_config):
        """Both methods should write identical files."""
        metadata_log = DatasetMetadata(
            name="parity_log",
            config=sample_config,
            sub_dir="train",
            version=1,
            logged_bscans=pl.DataFrame({"timestamp": [100, 200]}),
            contained_runs={"run_a"},
        )
        metadata_save = DatasetMetadata(
            name="parity_save",
            config=sample_config,
            sub_dir="train",
            version=1,
            logged_bscans=pl.DataFrame({"timestamp": [100, 200]}),
            contained_runs={"run_a"},
        )

        metadata_log.log_dataset(tmp_output_storage)
        save_dataset_metadata(metadata_save, tmp_output_storage)

        # Load and compare subset-level metadata
        loaded_log = load_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="parity_log",
            version=1,
            sub_dir="train",
        )
        loaded_save = load_dataset_metadata(
            dataset_storage=tmp_output_storage,
            name="parity_save",
            version=1,
            sub_dir="train",
        )

        assert loaded_log.config == loaded_save.config
        assert loaded_log.version == loaded_save.version
        assert len(loaded_log.logged_bscans) == len(loaded_save.logged_bscans)
        assert loaded_log.contained_runs == loaded_save.contained_runs
