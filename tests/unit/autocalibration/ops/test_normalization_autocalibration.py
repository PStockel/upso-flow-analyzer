import numpy as np

from flowanalyzer.autocalibration.ops.normalization import (
    NormalizationParameters,
    normalize_embeddings,
    normalize_flows,
)
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding


def mock_data(shape):
    """
    Generates artificial mock data for testing
    of the normalization pipeline

    Args:
        shape: shape of the data to be generated

    Returns:
        np.ndarray: Artificial data
    """

    mock_data = np.random.rand(shape)

    return mock_data


def test_normalization():
    """
    Tests the sample_emat_sensor_data function with mock data.
    """

    np.random.seed(42)  # Set seed for reproducibility

    num_of_embeddings = 50
    embedding_dim = 100
    embeddings = []
    references = []
    phase = "test"

    for _ in range(num_of_embeddings):
        embeddings.append(
            Embedding(
                timestamp=np.random.rand(),
                embedding_data=mock_data(embedding_dim),
            )
        )

    mock_flow_data = mock_data(num_of_embeddings)
    references = np.array(
        [
            FlowData(
                phase_name=phase,
                timestamp=np.random.rand(),
                flowrate=mock_flow_data[idx],
            )
            for idx in range(num_of_embeddings)
        ]
    )

    normalization_parameters = NormalizationParameters(
        embedding_min={phase: np.zeros((num_of_embeddings, 1))},
        embedding_max={phase: np.ones((num_of_embeddings, 1))},
        flow_max={phase: 1.0},
        flow_min={phase: 0.0},
    )

    embeddings_array = np.array([embedding.embedding_data for embedding in embeddings])
    embeddings_normalized = normalize_embeddings(
        phase=phase,
        embedding_data=embeddings_array,
        normalization_parameters=normalization_parameters,
    )
    flow_data_array = np.array([reference.flowrate for reference in references])
    reference_normalized = normalize_flows(
        phase=phase, flow_data=flow_data_array, normalization_parameters=normalization_parameters
    )

    assert np.min(reference_normalized) >= normalization_parameters.flow_min[phase], (
        "flow rate normalization failed (minimum)."
    )
    assert np.max(reference_normalized) <= normalization_parameters.flow_max[phase], (
        "flow rate normalization failed (maximum)."
    )
    assert np.all(np.min(embeddings_normalized) >= normalization_parameters.embedding_min[phase]), (
        "embedding normalization failed (minimum)."
    )
    assert np.all(np.max(embeddings_normalized) <= normalization_parameters.embedding_max[phase]), (
        "embedding normalization failed (maximum)."
    )


if __name__ == "__main__":
    test_normalization()
