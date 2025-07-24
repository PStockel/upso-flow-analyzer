import numpy as np

from flowanalyzer.autocalibration.config import AutoCalibrationConfig
from flowanalyzer.autocalibration.ops.autocalibration import AutoCalibrationModel, predict_flow_rate
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensordata.embedding import Embedding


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


def test_autocalibration():
    """
    Tests the auto-calibration module with mock data.
    """

    np.random.seed(42)  # Set seed for reproducibility

    num_of_flows = 100
    embedding_dim = 100
    phase = "test_phase"

    timestamps = np.arange(0, num_of_flows)
    emebddding_array = mock_embeddings(num_of_flows, embedding_dim)
    flow_data_array = mock_flowdata(num_of_flows)
    embeddings = [
        Embedding(embedding_data=emebddding_array[i], timestamp=timestamps[i])
        for i in range(num_of_flows)
    ]

    references = FlowData(
        timestamps=timestamps,
        flowrates=flow_data_array,
    )
    model = AutoCalibrationModel()
    model.fit(
        phase=phase,
        embeddings=embeddings,
        reference=references,
        config=AutoCalibrationConfig(),
    )

    estimate = predict_flow_rate(
        phase=phase,
        model=model,
        embedding=embeddings[0],
    )

    assert isinstance(estimate, float), "prediction failed."
