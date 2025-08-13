"""This module contains the fingerprint benchmarking functions"""

import os

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score

from flowanalyzer.data.flowdata.flowdata import FlowData
from flowanalyzer.data.sensordata.embedding import Embedding


def check_timestamp_alignment(
    embeddings: list[Embedding], references: dict[str, FlowData], allowed_delta: float = 1000
) -> bool:
    """
    Checks whether the embeddings and references share the same time domain

    Args:
        embeddings: List of embedding objects containing the embedding data.
        references: Dictionary of containing the flow data.
        allowed_delta: Allowed time difference in seconds

    Returns:
        check (bool): True of embeddings and references share the same time domain
    """

    # Get min and max times of embeddings
    min_embedding = np.inf
    max_embedding = 0
    for embedding in embeddings:
        max_embedding = max(max_embedding, embedding.timestamp)
        min_embedding = min(min_embedding, embedding.timestamp)

    # Get min and max times of references
    min_references = np.max([np.min(value.timestamps) for _, value in references.items()])
    max_references = np.min([np.max(value.timestamps) for _, value in references.items()])

    # Compare with delta
    check_min = np.abs(min_embedding - min_references) <= allowed_delta
    check_max = np.abs(max_embedding - max_references) <= allowed_delta

    return check_min and check_max


def trajectory_benchmark(embeddings: list[Embedding]) -> float:
    """
    Analyzes whether subsequent data points in m-dimensional space are close to each other
    or randomly scattered by comparing distances between consecutive points to overall distances.

    Args:
        embeddings: List of embedding objects containing the embedding data.

    Returns:
        score (float): Mean distance normalized to variance
    """

    full_embedding = np.array([embedding.embedding_data for embedding in embeddings])

    return np.mean(
        np.abs(np.diff(full_embedding, axis=0)) / np.sqrt(np.var(full_embedding, axis=0))
    )


def cluster_benchmark(
    embeddings: list[Embedding], references: dict[str, FlowData]
) -> tuple[int, int]:
    """
    Uses k-means clustering and silhouette score to find the probable number of
    of clusters in embedding and reference data.

    Args:
        embeddings: List of embedding objects containing the embedding data.
        references: Dictionary of containing the flow data.

    Returns:
        scores (tuple[int, int, int, int]): Number of clusters of embedding (index 0)
        and reference data (water: index 0, oil: index 1, and gas: index 2)
    """

    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

    full_embedding = np.array([embedding.embedding_data for embedding in embeddings])

    k_min = 2
    k_max = np.min(
        [
            10,
            references["water"].flowrates.size,
            references["oil"].flowrates.size,
            references["gas"].flowrates.size,
        ]
    )
    k_values = range(k_min, k_max)

    num_clusters = {}
    silhouette_scores = []

    for k in k_values:
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(full_embedding)
        silhouette_scores.append(silhouette_score(full_embedding, labels))

    num_clusters["embedding"] = k_values[np.argmax(silhouette_scores)]

    for key, value in references.items():
        silhouette_scores = []

        for k in k_values:
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42)
            labels = kmeans.fit_predict(value.flowrates.reshape(-1, 1))
            silhouette_scores.append(silhouette_score(value.flowrates.reshape(-1, 1), labels))

        num_clusters[key] = k_values[np.argmax(silhouette_scores)]

    return (
        num_clusters["embedding"],
        num_clusters["water"],
        num_clusters["oil"],
        num_clusters["gas"],
    )
