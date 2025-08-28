"""This module contains the fingerprint benchmarking functions"""

import io
import logging
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
from scipy.stats import pearsonr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Filenames, Jobnames


def check_timestamp_alignment(
    embeddings: list[Embedding], references: dict[str, FlowData], allowed_delta: float = 1000
) -> bool:
    """
    Checks whether the embeddings and references share the same time domain.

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
    min_references = np.max(
        [
            np.min([flowdata.timestamp for flowdata in flowdata_list])
            for _, flowdata_list in references.items()
        ]
    )
    max_references = np.min(
        [
            np.max([flowdata.timestamp for flowdata in flowdata_list])
            for _, flowdata_list in references.items()
        ]
    )

    # Compare with delta
    check_min = np.abs(min_embedding - min_references) <= allowed_delta
    check_max = np.abs(max_embedding - max_references) <= allowed_delta

    # Returns true if fingerprint and references share the same time domain
    return check_min and check_max


def get_stepsize_score(embeddings: list[Embedding]) -> float:
    """
    Analyzes whether subsequent data points in m-dimensional space are close to each other
    or randomly scattered by comparing distances between consecutive points to overall distances.

    Args:
        embeddings: List of embedding objects containing the embedding data.

    Returns:
        score (float): Mean distance normalized to variance
    """

    full_embedding = np.array([embedding.embedding_data for embedding in embeddings])

    return np.nanmean(
        np.abs(np.diff(full_embedding, axis=0)) / np.sqrt(np.var(full_embedding, axis=0))
    )


def get_cluster_score(
    embeddings: list[Embedding],
    references: dict[str, FlowData],
    k_min: int = 2,
    k_max_total: int = 10,
) -> tuple[dict[int, int, int, int], np.ndarray, dict[str, np.ndarray]]:
    """
    Uses k-means clustering and silhouette score to find the probable number of
    of clusters in embedding and reference data.

    Args:
        embeddings: List of embedding objects containing the embedding data.
        references: Dictionary containing the flow data.
        k_min: Minimum number of clusters
        k_max_total: Maximum number of clusters (less if less data is avaialble)

    Returns:
        scores (dict[int, int, int, int]): Number of clusters of embedding (index 0)
        and reference data (water: index 0, oil: index 1, and gas: index 2)
        embedding_labels (np.ndarray): Labels of embedding clusters
        reference_labels (dict[str, np.ndarray]): Labels of reference clusters
    """

    os.environ["LOKY_MAX_CPU_COUNT"] = "1"

    full_embeddings = np.array([embedding.embedding_data for embedding in embeddings])

    # Define k as of number of references with a maximum of k_max_total
    k_max = np.min(
        [len(references_list) for _, references_list in references.items()] + [k_max_total]
    )

    k_values = range(k_min, k_max)

    embedding_labels = []
    num_clusters_dict = {}
    silhouette_scores = []

    # Loop through possible k values, fit KMeans, and calculate silhouette score
    for k in k_values:
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=42)
        klabels = kmeans.fit_predict(full_embeddings)
        embedding_labels.append(klabels)
        silhouette_scores.append(silhouette_score(full_embeddings, klabels))

    # Number of clusters as k with maximum silhouette score
    num_clusters_dict["embedding"] = k_values[np.argmax(silhouette_scores)]
    embedding_labels = embedding_labels[np.argmax(silhouette_scores)]

    reference_labels = {}
    for key, flowdata_list in references.items():
        silhouette_scores = []
        key_labels = []
        flowrates = np.array([flowdata.flowrate for flowdata in flowdata_list])

        # Loop through possible k values, fit KMeans, and calculate silhouette score
        for k in k_values:
            kmeans = MiniBatchKMeans(n_clusters=k, random_state=42)
            klabels = kmeans.fit_predict(flowrates.reshape(-1, 1))
            key_labels.append(klabels)
            silhouette_scores.append(silhouette_score(flowrates.reshape(-1, 1), klabels))

        # Number of clusters as k with maximum silhouette score
        num_clusters_dict[key] = k_values[np.argmax(silhouette_scores)]
        reference_labels[key] = key_labels[np.argmax(silhouette_scores)]

    return num_clusters_dict, embedding_labels, reference_labels


def get_info_centroid_score(
    embeddings: list[Embedding],
    standardize: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Uses a PCA to find the number of meaningfull principal components by
    calculating the "center of mass" of the _explained_variance_ratio. The
    lower the dimensionality, the more strongly the information is condensed
    into a few axes.

    Args:
        embeddings: List of embedding objects containing the embedding data
        standardize: Flat whether data is standardized

    Returns:
        transformed_embeddings (np.ndarray): PCA-transformed embeddings
        explained_var_ratio (np.ndarray): Explained variance ratio of PCA
        score (float): Weighted center of _explained_variance_ratio
    """

    full_embedding = np.array([embedding.embedding_data for embedding in embeddings])

    if standardize:
        full_embedding = StandardScaler().fit_transform(full_embedding)

    pca = PCA()
    transformed_embeddings = pca.fit_transform(full_embedding)
    explained_var_ratio = pca.explained_variance_ratio_

    weighted_sum = np.sum(
        explained_var_ratio * np.linspace(1, explained_var_ratio.size, explained_var_ratio.size)
    ) / np.sum(explained_var_ratio)

    return transformed_embeddings, explained_var_ratio, weighted_sum


def correlation_benchmark(
    logger: Optional[logging.Logger],
    embeddings_aggregated: list[Embedding],
    references_aggregated: list[FlowData],
) -> dict[str, float]:
    """
    Correlates the aggregated embeddings and references per phase (water, oil,
    liquid, and gas depending on configuration). A dictionary with the corresponding
    phase as key and correlation is returned.

    Args:
        embeddings_aggregated: List of aggregated embedding objects.
        references_aggregated: List of aggregated reference objects.

    Returns:
        correlations_dict (dict[str, float]): Dictionary of correlations
    """

    correlations_dict = {}

    for key, embeddings_aggregated_list in embeddings_aggregated.items():
        # Check if item is also in references, otherwise continue
        if key not in references_aggregated.keys():
            logger.warning(f"Key {key} not found in references. Continue with next key.")
            continue

        full_embedding = np.array(
            [
                embedding_aggregated.embedding_data
                for embedding_aggregated in embeddings_aggregated_list
            ]
        )

        flowrates = np.array([flowdata.flowrate for flowdata in references_aggregated[key]])

        scaler = StandardScaler()
        full_embedding = scaler.fit_transform(full_embedding)

        correlations = []
        for embedding_idx in range(full_embedding.shape[1]):
            corr, _ = pearsonr(full_embedding[:, embedding_idx], flowrates)
            correlations.append(np.abs(corr))

        correlations_dict[key] = np.nanmean(correlations)

    return correlations_dict


def flatten_dict(
    d: dict[str, dict | float], parent_key: str = "", sep: str = "."
) -> dict[str, float]:
    """
    Flattens the input dictionary by a recursive approach.

    Args:
        d (dict): Nested unflattened dictionary
        parent_key (str): Key of parent dictionary
        sep (str): Separator string between parent and d

    Returns:
        flattened_dict (dict[str, float]): Flattened dictionary
    """

    items = {}
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.update(flatten_dict(v, new_key, sep=sep))
        else:
            items[new_key] = v

    return items


def save_benchmark_results(
    benchmark_results: dict[str, dict[str, float]],
    data_storage: DataStorage,
    subdir: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
):
    """
    Save the benchmark results results to a file.

    Args:
        benchmark_results (dict[str, dict[str, float]]): Dictionary containing the benchmark
            results to save.
        data_storage (DataStorage): DataStorage object to handle the saving of the results.
        subdir (Optional[str | Path]): Subdirectory where the results should be saved.
              E.G. Job_name of dagster run. Optional defaults to empty string.
        logger: A logger object to use for logging messages.
    """

    filepath = Path(*[subdir, Dirnames.benchmark, Filenames.benchmark_results])

    with io.BytesIO() as buffer:
        with h5py.File(buffer, "w") as file:
            for key, value in flatten_dict(benchmark_results).items():
                file.create_dataset(key, data=value)
        buffer.seek(0)
        data_storage.mkdir(Path(filepath).parent, exist_ok=True)
        data_storage.put(filepath, buffer)
    if logger:
        logger.info(f"Benchmark results saved to: {filepath}")


def load_evaluation_metrics(
    data_storage: DataStorage,
    logger: Optional[logging.Logger] = None,
) -> dict[str, float]:
    """
    Load the evaluation results results to a file.

    Args:
        data_storage (DataStorage): DataStorage object to handle the saving of the results.
        logger: A logger object to use for logging messages.

    Returns:
        evaluation_results (dict[str, Union[str, float]]): Dictionary with autocalubration results
    """

    file_path = Path(
        *[
            Jobnames.autocalibration_test,
            Filenames.evaluation_metrics,
        ]
    )

    try:
        with data_storage.get(file_path) as data:
            evaluation_results = {}

            with h5py.File(data, "r") as f:

                def collect(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        evaluation_results[name.replace("/", ".")] = obj[()]  # Read the dataset

                f.visititems(collect)

        log_msg = f"File {Filenames.evaluation_metrics} loaded from: {file_path}"
        logger.info(log_msg)

        return evaluation_results

    except FileNotFoundError:
        error_msg = (
            f"Report {Filenames.evaluation_metrics} not found at {file_path}. "
            f"Returning default instance."
        )
        logger.warning(error_msg)

        return {"Evaluation metrics": "Instance not found"}
