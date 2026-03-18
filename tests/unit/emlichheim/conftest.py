"""Fixtures for emlichheim fitting and inference tests.

Provides reusable fixtures for:
- Mock MLflow resources and models
- Mock sensor files and doppler data
- Temporary storage using LocalDataStorage
- Resource dictionaries for job execution
"""

from unittest.mock import MagicMock

import pytest

from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.localdatastorage import LocalDataStorage
from flowanalyzer.model.emlichheim.noisecleaning import EmlichheimNoiseCleaningModel

# Test data constants for reusability
EMLICHHEIM_MODEL_NAME = "ex-emlichheimnoisecleaning"
EMLICHHEIM_NCO_FREQUENCY = 20000.0
TEST_SENSOR_FILE_NAME = "test_doppler_sensor"
TEST_MLFLOW_RUN_ID = "test_mlflow_run_id"


# ----------------------------- Mock Fixtures ----------------------------- #


@pytest.fixture
def mock_mlflow_resource():
    """Create mock MLflow resource with run_id and load_model method.

    Returns:
        MagicMock: Mock MLflow resource with mlflow_run_id attribute
            and load_model method.
    """
    mlflow_resource = MagicMock()
    mlflow_resource.mlflow_run_id = TEST_MLFLOW_RUN_ID
    mlflow_resource.load_model.return_value = MagicMock(spec=EmlichheimNoiseCleaningModel)
    return mlflow_resource


@pytest.fixture
def mock_noise_cleaning_model():
    """Create mock EmlichheimNoiseCleaningModel with transfer function.

    Returns:
        MagicMock: Mock noise cleaning model with:
            - name attribute
            - nco_frequency attribute
            - transfer_function_model with predict method
            - fit method
    """
    model = MagicMock(spec=EmlichheimNoiseCleaningModel)
    model.name = EMLICHHEIM_MODEL_NAME
    model.nco_frequency = EMLICHHEIM_NCO_FREQUENCY

    # Mock transfer function model
    transfer_model = MagicMock()
    transfer_model.predict.return_value = [MagicMock()]
    unwrapped_model = MagicMock()
    unwrapped_model.nco_frequency = EMLICHHEIM_NCO_FREQUENCY
    transfer_model.unwrap_python_model.return_value = unwrapped_model
    model.transfer_function_model = transfer_model

    return model


@pytest.fixture
def mock_sensor_files():
    """Create list of mock EmatSensorDataFile objects.

    Returns:
        list[MagicMock]: List of 10 mock sensor files with:
            - filename attributes (sensor_file_0.hdf5, sensor_file_1.hdf5, etc.)
            - Spec of EmatSensorDataFile
    """
    files = []
    for i in range(10):
        mock_file = MagicMock(spec=EmatSensorDataFile)
        mock_file.filename = f"sensor_file_{i}.hdf5"
        files.append(mock_file)
    return files


@pytest.fixture
def mock_doppler_state():
    """Create mock DopplerStateData with timestamps and IQ samples.

    Returns:
        MagicMock: Mock doppler state with:
            - timestamps attribute (list of 4 timestamps)
            - iq_ch1, iq_ch2 attributes (for multi-channel processing)
    """
    state = MagicMock()
    state.timestamps = [0.0, 1.0, 2.0, 3.0]
    state.iq_ch1 = MagicMock()
    state.iq_ch2 = MagicMock()
    return state


# ----------------------------- Storage Fixtures ----------------------------- #


@pytest.fixture
def emlichheim_input_storage(tmp_path) -> LocalDataStorage:
    """Create temporary EMAT input storage for sensor files.

    Args:
        tmp_path: pytest tmp_path fixture.

    Returns:
        LocalDataStorage: Temporary storage for EMAT sensor files.
    """
    storage_path = tmp_path / "emat_input"
    storage_path.mkdir()
    return LocalDataStorage(base_path=str(storage_path))


@pytest.fixture
def emlichheim_output_storage(tmp_path) -> LocalDataStorage:
    """Create temporary output storage for processed data.

    Args:
        tmp_path: pytest tmp_path fixture.

    Returns:
        LocalDataStorage: Temporary storage for output data.
    """
    output_path = tmp_path / "output"
    output_path.mkdir()
    return LocalDataStorage(base_path=str(output_path))


@pytest.fixture
def emlichheim_delta_storage(tmp_path) -> LocalDataStorage:
    """Create temporary Delta Lake storage.

    Args:
        tmp_path: pytest tmp_path fixture.

    Returns:
        LocalDataStorage: Temporary storage for Delta tables.
    """
    delta_path = tmp_path / "delta"
    delta_path.mkdir()
    return LocalDataStorage(base_path=str(delta_path))


@pytest.fixture
def emlichheim_config_storage(tmp_path) -> LocalDataStorage:
    """Create temporary configuration storage for sensor configs.

    Args:
        tmp_path: pytest tmp_path fixture.

    Returns:
        LocalDataStorage: Temporary storage for sensor configuration files.
    """
    config_path = tmp_path / "config"
    config_path.mkdir()
    return LocalDataStorage(base_path=str(config_path))


# ----------------------------- Resource Dictionary Fixtures ----------------------------- #


@pytest.fixture
def emlichheim_fitting_resources(
    mock_mlflow_resource,
    emlichheim_output_storage,
):
    """Create resources dict for fitting ops testing.

    Args:
        mock_mlflow_resource: Mock MLflow resource fixture.
        emlichheim_output_storage: Temporary output storage fixture.

    Returns:
        dict: Resources dictionary for build_op_context or execute_in_process.
            Includes:
            - output_storage: Real LocalDataStorage
            - mlflow_resource: Mock MLflow
            - set_configuration: False (normal mode)
    """
    return {
        "output_storage": emlichheim_output_storage,
        "mlflow_resource": mock_mlflow_resource,
        "set_configuration": False,
    }


@pytest.fixture
def emlichheim_inference_resources(
    mock_mlflow_resource,
    emlichheim_input_storage,
    emlichheim_output_storage,
    emlichheim_delta_storage,
    emlichheim_config_storage,
):
    """Create resources dict for inference ops testing.

    Args:
        mock_mlflow_resource: Mock MLflow resource fixture.
        emlichheim_input_storage: Temporary EMAT input storage fixture.
        emlichheim_output_storage: Temporary output storage fixture.
        emlichheim_delta_storage: Temporary Delta storage fixture.
        emlichheim_config_storage: Temporary config storage fixture.

    Returns:
        dict: Resources dictionary for build_op_context or execute_in_process.
            Includes all storage resources and MLflow mock.
    """
    return {
        "mlflow_resource": mock_mlflow_resource,
        "emat_input_storage": emlichheim_input_storage,
        "output_storage": emlichheim_output_storage,
        "output_storage_delta_lake": emlichheim_delta_storage,
        "configuration_storage": emlichheim_config_storage,
        "set_configuration": False,
        "empty_processed": False,
    }
