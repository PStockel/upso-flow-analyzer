import numpy as np

from flowanalyzer.autocalibration.ops.normalization_embedding import (
    EmbeddingNormalizationParams,
    normalize_embeddings,
)
from flowanalyzer.autocalibration.ops.normalization_flow import (
    FlowNormalizationParams,
    normalize_flows,
)
from flowanalyzer.data.flow.flowdata import FlowData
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
    phase = "oil"

    for _ in range(num_of_embeddings):
        embeddings.append(
            Embedding(
                timestamp=np.random.rand(),
                embedding_data=mock_data(embedding_dim),
            )
        )

    mock_flow_data = mock_data(num_of_embeddings)
    references = {
        phase: [
            FlowData(
                phase_name=phase,
                timestamp=np.random.rand(),
                flowrate=mock_flow_data[idx],
            )
            for idx in range(num_of_embeddings)
        ]
    }

    embedding_normalization_parameters = EmbeddingNormalizationParams(
        embedding_shift=np.zeros((num_of_embeddings, 1)),
        embedding_scale=np.ones((num_of_embeddings, 1)),
        dims_to_ignore=np.array([], dtype=int),
        total_data_seen=1,
    )
    flow_normalization_parameters = FlowNormalizationParams(
        flow_shift={phase: np.array(0.0)},
        flow_scale={phase: np.array(1.0)},
        total_data_seen=1,
    )

    embeddings_normalized = normalize_embeddings(
        embeddings=embeddings,
        normalization_parameters=embedding_normalization_parameters,
    )
    embeddings_normalized = np.array(
        [embedding.embedding_data for embedding in embeddings_normalized]
    )

    reference_normalized = normalize_flows(
        flowdata_for_phases=references, normalization_parameters=flow_normalization_parameters
    )
    reference_normalized = np.array(
        [reference.flowrate for reference in reference_normalized[phase]]
    )

    assert abs(np.mean(reference_normalized)) < 1, "flow rate normalization failed (mean)."
    assert abs(np.std(reference_normalized) - 1) < 1, "flow rate normalization failed (std)."
    assert np.all(np.mean(embeddings_normalized) < 1), "embedding normalization failed (mean)."
    assert np.all((np.std(embeddings_normalized) - 1) < 1), "embedding normalization failed (std)."


if __name__ == "__main__":
    test_normalization()
