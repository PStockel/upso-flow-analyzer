"""Test fixtures for flowregime unit tests."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.utils.filenames import Jobnames


@pytest.fixture
def datahandler_input_storage(tmp_path) -> LocalDataStorage:
    """Create temporary datahandler input storage."""
    storage_path = tmp_path / "datahandler_input"
    storage_path.mkdir()
    return LocalDataStorage(base_path=str(storage_path))


@pytest.fixture
def output_storage(tmp_path) -> LocalDataStorage:
    """Create temporary output storage for fallback."""
    storage_path = tmp_path / "output"
    storage_path.mkdir()
    return LocalDataStorage(base_path=str(storage_path))


@pytest.fixture
def mlflow_resource() -> MagicMock:
    """Create mock MLflow resource for fitting tests."""
    mock = MagicMock()
    mock.mlflow_run_id = "test-run-id"
    return mock


@pytest.fixture
def seed_datahandler_files(datahandler_input_storage) -> tuple[LocalDataStorage, list[Path]]:
    """Create temporary HDF5 files with valid timestamped names.

    Returns:
        Tuple of (LocalDataStorage, list of created file paths)
    """
    storage = datahandler_input_storage
    base_path = Path(storage.base_path)

    # Create files with valid timestamp naming pattern
    test_files = [
        base_path / "mux_config_20251024_070000_001.hdf5",
        base_path / "mux_config_20251024_080000_001.hdf5",
        base_path / "mux_config_20251024_090000_001.hdf5",
    ]
    for file in test_files:
        file.write_bytes(b"")  # Empty file for discovery tests

    return storage, test_files


@pytest.fixture
def seed_fallback_files(output_storage) -> tuple[LocalDataStorage, list[Path]]:
    """Create temporary HDF5 files in fallback location.

    Files are created under the datahandler_emulation job subdirectory.

    Returns:
        Tuple of (LocalDataStorage, list of created file paths)
    """
    storage = output_storage
    base_path = Path(storage.base_path)

    # Create datahandler_emulation subdirectory
    emulation_dir = base_path / Jobnames.datahandler_emulation
    emulation_dir.mkdir(parents=True)

    # Create files with valid timestamp naming pattern
    test_files = [
        emulation_dir / "mux_config_20251024_070000_001.hdf5",
        emulation_dir / "mux_config_20251024_080000_001.hdf5",
    ]
    for file in test_files:
        file.write_bytes(b"")

    return storage, test_files
