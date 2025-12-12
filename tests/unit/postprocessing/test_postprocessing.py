import numpy as np
from sklearn.decomposition import PCA

from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragefactory import create_data_storage
from flowanalyzer.fingerprint.ops.postprocessing import (
    EmbeddingPostprocessingParams,
    reduce_embeddings,
)


def mock_data(num_of_embeddings=100, num_of_dimensions=512):
    """
    Generates artificial mock data for testing of the postprocessing pipeline

    Args:
        num_of_embeddings: Number of embeddings
        num_of_dimensions: Number of embedding dimensions

    Returns:
        np.ndarray: Artificial IQ data of complex data type
    """

    mock_scan_data = np.random.rand(num_of_embeddings, 1, num_of_dimensions)

    return mock_scan_data


def test_reduce_embedding():
    """
    Tests the postprocess_emat_sensor_data function with mock data.
    """

    np.random.seed(42)  # Set seed for reproducibility

    num_of_embeddings = 25
    embeddings = []
    mock_scan_data = mock_data(num_of_embeddings=num_of_embeddings, num_of_dimensions=512)

    for embedding_idx in range(num_of_embeddings):
        current_embedding = Embedding(
            timestamp=np.random.rand(),
            embedding_data=mock_scan_data[embedding_idx],
            source_file=DataFile(
                "./source_short_config_20240506_121212_000.hdf5", storage=create_data_storage(".")
            ),
        )

        embeddings.append(current_embedding)

    pca: PCA = PCA().fit(mock_scan_data[:, 0, :])

    postprocessing_parameters = EmbeddingPostprocessingParams(
        embedding_list=embeddings,
        pca=pca,
        dims_to_keep=12,
        total_data_seen=1,
    )

    embeddings_reduced = reduce_embeddings(
        embeddings=embeddings, postprocessing_parameters=postprocessing_parameters
    )

    assert len(embeddings_reduced) == len(embeddings), (
        f"Wrong length of embeddings_reduced. Got {len(embeddings_reduced)} "
        "instead of {len(embeddings)}."
    )

    assert embeddings_reduced[0].embedding_data.shape == (1, 12), (
        f"Wrong shape of scan_data. Got {embeddings_reduced[0].embedding_data.shape} "
        "instead of (1, 12)."
    )

    for embedding_reduced in embeddings_reduced:
        assert not np.isnan(embedding_reduced.embedding_data).any(), "Embedding contains nans."
        assert not np.isinf(embedding_reduced.embedding_data).any(), "Embedding contains infs."
        assert not np.all(embedding_reduced.embedding_data == 0), "Embedding contains only zeros."
