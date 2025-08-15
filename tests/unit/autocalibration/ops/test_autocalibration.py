from unittest.mock import MagicMock

import numpy as np
from pytest import fixture

from flowanalyzer.autocalibration.configs import AutoCalibrationConfig
from flowanalyzer.autocalibration.ops.autocalibration import AutoCalibrationModel
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage

np.random.seed(42)  # Set seed for reproducibility
NUM_OF_FLOWS = 100
EMBEDDING_DIM = 100
PHASE = "test_phase"


@fixture
def mock_data_storage():
    """
    Mocks a DataStorage instance for testing purposes.
    """
    storage = MagicMock(type=DataStorage)
    storage.get_path.return_value = "./mock_storage"
    return storage


@fixture
def auto_calibration_model(mock_data_storage):
    """
    Mocks an AutoCalibrationModel instance for testing purposes.
    """
    return AutoCalibrationModel(model_storage=mock_data_storage, model_id="test_model")


def mock_embeddings(n_embeddings, embedding_dim):
    """
    Generates mock embeddings and timestamps for testing normalization.

    Args:
        n_embeddings (int): Number of embeddings to generate.
        embedding_dim (int): Dimension of the embedding vector.

    Returns:
        np.ndarray: Mock embeddings
    """

    return np.random.rand(n_embeddings, embedding_dim)


def mock_flowdata(n_flows_values):
    """
    Generates mock flow data for testing normalization.

    Args:
        n_flows_values (int): Number of flow values to generate.
    Returns:
        np.ndarray: Mock flow data
    """

    return np.random.rand(n_flows_values)


def test_autocalibration(auto_calibration_model: AutoCalibrationModel):
    """
    Tests the auto-calibration module with mock data.
    """
    timestamps = np.arange(0, NUM_OF_FLOWS)
    embedding_array = mock_embeddings(NUM_OF_FLOWS, EMBEDDING_DIM)
    flow_data_array = mock_flowdata(NUM_OF_FLOWS)
    embeddings = [
        Embedding(embedding_data=embedding_array[i], timestamp=timestamps[i])
        for i in range(NUM_OF_FLOWS)
    ]

    references = [
        FlowData(
            phase_name=PHASE,
            timestamp=timestamps[idx],
            flowrate=flow_data_array[idx],
        )
        for idx in range(len(timestamps))
    ]

    auto_calibration_model.fit(
        phase=PHASE,
        embeddings=embeddings,
        flowdata_reference=references,
        bayes_alpha_1=AutoCalibrationConfig().bayes_alpha_1,
        bayes_alpha_2=AutoCalibrationConfig().bayes_alpha_2,
    )

    estimate = auto_calibration_model.predict_flowrate(
        phase=PHASE,
        embedding=embeddings[0],
    )

    assert isinstance(estimate, float), "prediction failed."
