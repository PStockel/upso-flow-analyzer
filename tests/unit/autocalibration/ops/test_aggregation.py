import numpy as np

from flowanalyzer.autocalibration.configs import AggregationConfig
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_training_data,
)
from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensordata.embedding import Embedding


def mock_embeddings(n_embeddings, embedding_dim, sampling_time=60):
    """
    Generates mock embeddings and timestamps for testing normalization.

    Args:
        n_embeddings (int): Number of embeddings to generate.
        embedding_dim (int): Dimension of the embedding vector.
        sampling_time (int, optional): Time interval between embeddings. Defaults to 60 seconds.
    Returns:
        tuple: A tuple containing:
            - np.ndarray: Mock embeddings
            - np.ndarray: Mock timestamps
    """
    mock_timestamps = np.arange(0, n_embeddings * sampling_time, sampling_time)
    mock_embeddings = np.ones((1, embedding_dim)) * mock_timestamps.reshape(-1, 1)

    return mock_embeddings, mock_timestamps


def mock_flowdata(n_flows_values, sampling_time=15 * 60):
    """
    Generates mock embeddings and timestamps for testing normalization.

    Args:
        n_embeddings (int): Number of embeddings to generate.
        embedding_dim (int): Dimension of the embedding vector.
        sampling_time (int, optional): Time interval between embeddings. Defaults to 60 seconds.
    Returns:
        tuple: A tuple containing:
            - np.ndarray: Mock embeddings
            - np.ndarray: Mock timestamps
    """

    mock_timestamps = (
        np.arange(0, n_flows_values * sampling_time, sampling_time)
        + np.random.rand(n_flows_values) * sampling_time / 0.1
    )
    mock_flow_data = mock_timestamps

    return mock_flow_data, mock_timestamps


def test_aggregation():
    """
    Tests the sample_emat_sensor_data function with mock data.
    """

    np.random.seed(42)  # Set seed for reproducibility

    num_of_flows = 100
    flow_sampling_time = 15 * 60  # 15 minutes
    embeddings_sampling_time = 60  # 1 minute
    num_of_embeddings = num_of_flows * (flow_sampling_time // embeddings_sampling_time)
    embedding_dim = 100

    mock_embeddings_data, mock_embedding_timestamps = mock_embeddings(
        num_of_embeddings, embedding_dim, embeddings_sampling_time
    )
    mock_flow_data, mock_flow_timestamps = mock_flowdata(num_of_flows, flow_sampling_time)

    off_area_embeddings = (0.1, 0.2)
    off_area_flow_data = (0.7, 0.8)
    mock_embeddings_data = mock_embeddings_data[
        np.bitwise_or(
            mock_embedding_timestamps <= off_area_embeddings[0] * mock_embedding_timestamps[-1],
            mock_embedding_timestamps >= off_area_embeddings[1] * mock_embedding_timestamps[-1],
        )
    ]
    mock_embedding_timestamps = mock_embedding_timestamps[
        np.bitwise_or(
            mock_embedding_timestamps <= off_area_embeddings[0] * mock_embedding_timestamps[-1],
            mock_embedding_timestamps >= off_area_embeddings[1] * mock_embedding_timestamps[-1],
        )
    ]
    mock_flow_data = mock_flow_data[
        np.bitwise_or(
            mock_flow_timestamps <= off_area_flow_data[0] * mock_flow_timestamps[-1],
            mock_flow_timestamps >= off_area_flow_data[1] * mock_flow_timestamps[-1],
        )
    ]
    mock_flow_timestamps = mock_flow_timestamps[
        np.bitwise_or(
            mock_flow_timestamps <= off_area_flow_data[0] * mock_flow_timestamps[-1],
            mock_flow_timestamps >= off_area_flow_data[1] * mock_flow_timestamps[-1],
        )
    ]

    embeddings = [
        Embedding(
            timestamp=mock_embedding_timestamps[i],
            embedding_data=mock_embeddings_data[i],
        )
        for i in range(len(mock_embedding_timestamps))
    ]

    references = {
        "water": FlowData(
            phase_name="water",
            timestamps=mock_flow_timestamps,
            flowrates=mock_flow_data,
        ),
        "oil": FlowData(
            phase_name="oil",
            timestamps=mock_flow_timestamps,
            flowrates=mock_flow_data,
        ),
        "gas": FlowData(
            phase_name="gas",
            timestamps=mock_flow_timestamps,
            flowrates=mock_flow_data,
        ),
    }

    embeddings_aggregated, reference_aggregated = aggregate_training_data(
        embeddings=embeddings, reference=references, config=AggregationConfig()
    )

    embedding_timestamps_aggregated = np.array(
        [embedding.timestamp for embedding in embeddings_aggregated["gas"]]
    )
    embedding_array_aggregated = np.array(
        [embedding.embedding_data for embedding in embeddings_aggregated["gas"]]
    )

    flow_data_aggregated = reference_aggregated["gas"].flowrates
    flow_timestamps_aggregated = reference_aggregated["gas"].timestamps

    assert np.all(embedding_timestamps_aggregated == flow_timestamps_aggregated), (
        "Timestamps of embeddings and flow data do not match."
    )
    assert np.all(
        (embedding_array_aggregated[:, 0] - flow_data_aggregated) / flow_data_aggregated < 0.1
    ), "flow rate normalization failed (maximum)."


if __name__ == "__main__":
    test_aggregation()
