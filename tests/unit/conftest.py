# conftest.py
import os
from types import SimpleNamespace

import mlflow
import pytest

from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from tests.unit.fingerprint.helper_classes import MockSensorFile


@pytest.fixture(scope="session", autouse=True)
def set_test_environment():
    os.environ["AZURE_STORAGE_ACCOUNT_NAME_IN"] = "test_account_in"
    os.environ["AZURE_STORAGE_ACCOUNT_NAME_OUT"] = "test_account_out"
    os.environ["AZUREML_DATAREFERENCE_MY_MOUNTED_DATA"] = "/mnt/my_mounted_data"
    yield
    # Clean up environment variables if needed
    del os.environ["AZURE_STORAGE_ACCOUNT_NAME_IN"]
    del os.environ["AZURE_STORAGE_ACCOUNT_NAME_OUT"]
    del os.environ["AZUREML_DATAREFERENCE_MY_MOUNTED_DATA"]


@pytest.fixture
def tmp_input_storage(tmp_path) -> LocalDataStorage:
    in_path = tmp_path / "in"
    in_path.mkdir()
    return LocalDataStorage(base_path=str(in_path))


@pytest.fixture
def tmp_output_storage(tmp_path) -> LocalDataStorage:
    out_path = tmp_path / "out"
    out_path.mkdir()
    return LocalDataStorage(base_path=str(out_path))


@pytest.fixture
def tmp_mlflow(tmp_path):
    tracking_dir = tmp_path / "mlruns"
    tracking_dir.mkdir()
    # Use SQLite backend instead of filesystem to avoid deprecation warning
    sqlite_db = tmp_path / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{sqlite_db}")
    mlflow.set_experiment("Default")
    with mlflow.start_run() as run:
        yield SimpleNamespace(
            client=mlflow.tracking.MlflowClient(),
            mlflow_run_id=run.info.run_id,
        )


@pytest.fixture
def mock_sensor_files(tmp_path):
    """Return a small list of mock sensor files with valid timestamped names."""
    base_dt = 20250101
    base_time_seconds = 120000  # HHMMSS as integer
    files: list[MockSensorFile] = []
    for i in range(3):
        time_component = base_time_seconds + i * 100
        filepath = tmp_path / f"dummywell_{base_dt}_{time_component:06d}_{i:03d}.hdf5"
        filepath.write_bytes(b"")
        files.append(MockSensorFile(filepath))
    return files
