"""Fixtures for gaslift preprocessing tests."""

import pandas as pd
import pytest

from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.resources import reference_output_storage, reference_storage

# Test data constants for reusability
GASLIFT_FILE_NAME = "test_gaslift_Foster"  # Must contain filter_string="test"
GASLIFT_TIME_COLUMN = 0
GASLIFT_DATA_COLUMNS = [1, 2, 3]  # Indices for gaslift1, gaslift2, gaslift3


# Module-level dict with real Dagster ResourceDefinitions for execute_in_process
gaslift_resources = {
    "reference_storage": reference_storage,
    "reference_output_storage": reference_output_storage,
}


@pytest.fixture
def seed_gaslift_files(tmp_path) -> tuple[LocalDataStorage, dict]:
    """Create temporary CSV with gaslift test data.

    Creates a single CSV file with datetime + 3 gaslift columns.
    This will produce ONE gaslift group: {filename_stem}_gaslift

    Returns:
        Tuple of (LocalDataStorage, metadata_dict)

        metadata_dict contains:
            - expected_group_name: string name of the single group created
            - raw_file: Path to created CSV file
            - expected_rows: number of data rows
            - input_columns: list of input column names
    """
    storage_path = tmp_path / "gaslift_raw"
    storage_path.mkdir()

    # Create time series within default time window (2025-01-01 to 2025-12-31)
    times = [
        "2025-06-01 00:00:00",
        "2025-06-01 01:00:00",
        "2025-06-01 02:00:00",
        "2025-06-01 03:00:00",
    ]

    df = pd.DataFrame(
        {
            "datetime": times,
            "gaslift1": [100.0, 110.0, 120.0, 130.0],
            "gaslift2": [200.0, 210.0, 220.0, 230.0],
            "gaslift3": [300.0, 310.0, 320.0, 330.0],
        }
    )

    file_path = storage_path / f"{GASLIFT_FILE_NAME}.csv"
    df.to_csv(file_path, index=False)

    storage = LocalDataStorage(base_path=str(storage_path))

    # Group name follows pattern: {filename_stem.lower()}_{group_type}
    # e.g., "test_gaslift_foster_gaslift"
    expected_group_name = f"{GASLIFT_FILE_NAME.lower()}_gaslift"

    metadata = {
        "expected_group_name": expected_group_name,
        "raw_file": file_path,
        "expected_rows": len(times),
        "input_columns": list(df.columns),
    }

    return storage, metadata


@pytest.fixture
def gaslift_input_storage(seed_gaslift_files) -> LocalDataStorage:
    """Create temporary input storage for gaslift data."""
    storage, _ = seed_gaslift_files
    return storage


@pytest.fixture
def gaslift_output_storage(tmp_path) -> LocalDataStorage:
    """Create temporary output storage for gaslift data."""
    out_path = tmp_path / "gaslift_out"
    out_path.mkdir()
    return LocalDataStorage(base_path=str(out_path))
