"""Module for evaluating embeddings against reference flowrate data in the backbone training."""

from logging import Logger

import matplotlib

matplotlib.use("Agg")

import mlflow
import numpy as np
import pandas as pd
from joblib import parallel_backend
from matplotlib import pyplot as plt
from scipy.stats import pearsonr
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from flowanalyzer.autocalibration.core.aggregation import AggregationParams
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import Embedding


def evaluate_embeddings(
    embeddings: list[Embedding], reference_data: dict[str, list[FlowData]], logger: Logger
):
    """
    Evaluates the embeddings including calculation of the corresponding metrics and subsequent
    logging of the metrics with MLFlow.

    Args:
        embeddings (list[Embedding]): List of Embedding objects to evaluate.
        reference_data (dict[str,list[FlowData]]): Dictionary with FlowData for different phases.
        logger (Logger): Logger for logging information.
    """

    correlation_dict = evaluate_correlations(
        embeddings=embeddings, references=reference_data, logger=logger
    )
    stepsize_score = evaluate_stepsize(embeddings=embeddings)
    cluster_score = evaluate_clusters(embeddings=embeddings, references=reference_data)
    weighted_sum = evaluate_pca(embeddings=embeddings)

    log_metrics(
        correlation_dict=correlation_dict,
        stepsize_score=stepsize_score,
        cluster_score=cluster_score,
        weighted_sum=weighted_sum,
    )


def log_metrics(
    correlation_dict: dict[str, dict[str, list[float]]],
    stepsize_score: float,
    cluster_score: dict[str, int],
    weighted_sum: float,
):
    """
    Log the benchmark metrics of the trained backbone model, i.e., correlation, ratio of subsequent
    stepsize to mean stepsize, number of clusters in embedding and reference data and weighted
    number of principal components.

    Args:
        correlation_dict (dict[str, dict[str, list[float]]]): Dictionary with correlation results.
        stepsize_score (float): Ratio of subsequent stepsize to mean stepsize.
        cluster_score (dict[str, int]): Dictionary with number of clusters in
            embeddings as well as reference.
        weighted_sum (float): Relative weighted center of principal components
    """

    for phase in correlation_dict:
        data = np.array(correlation_dict[phase]["corr"])
        fig, ax = plt.subplots()
        ax.plot(np.abs(data))
        ax.set_title(f"Embedding Correlation - {phase}")
        ax.set_xlabel("Embedding Dimension")
        ax.set_ylabel("Correlation Coefficient (absolute)")

        mlflow.log_figure(fig, artifact_file=f"embedding_correlation_{phase}.png")
        plt.close(fig)

    # Build metric dictionary dynamically based on available phases
    metric_dict = {
        "stepsize_score": stepsize_score,
        "embedding_clusters": cluster_score["embedding"],
        "weighted_sum": weighted_sum,
    }
    # Add cluster scores for all available phases (excluding "embedding")
    for phase, n_clusters in cluster_score.items():
        if phase != "embedding":
            metric_dict[f"{phase}_clusters"] = n_clusters

    metric_dataframe = pd.DataFrame([metric_dict])

    correlation_dataframe = pd.DataFrame(
        [(phase, np.abs(correlation_dict[phase]["corr"])) for phase in correlation_dict],
        columns=["phase", "correlation"],
    )

    # Max correlation
    max_correlation_dataframe = pd.DataFrame(
        [(phase, np.max(np.abs(correlation_dict[phase]["corr"]))) for phase in correlation_dict],
        columns=["phase", "max_correlation"],
    )

    # Mean correlation
    mean_correlation_dataframe = pd.DataFrame(
        [(phase, np.mean(np.abs(correlation_dict[phase]["corr"]))) for phase in correlation_dict],
        columns=["phase", "mean_correlation"],
    )

    mlflow.log_table(data=metric_dataframe, artifact_file="metrics.json")

    mlflow.log_table(data=correlation_dataframe, artifact_file="embedding_correlation.json")

    mlflow.log_table(
        data=mean_correlation_dataframe, artifact_file="mean_embedding_correlation.json"
    )
    mlflow.log_table(data=max_correlation_dataframe, artifact_file="max_embedding_correlation.json")


def evaluate_correlations(
    embeddings: list[Embedding], references: dict[str, list[FlowData]], logger: Logger
) -> dict[str, dict[str, list[float]]]:
    """
    Evaluates the quality of embeddings by calculating the Pearson correlation
    coefficient between each dimension of the embeddings and the flowrate from
    the reference data.

    Args:
        embeddings (list[Embedding]): List of Embedding objects to evaluate.
        references (dict[str,list[FlowData]]): Dictionary with FlowData for different phases.
        logger (Logger): Logger for logging information.

    Returns:
        correlation_dict (dict[str, dict[str, list[float]]]): Dictionary with correlations
    """

    aggregation_parameters = AggregationParams(
        add_histogram_features=False,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=True,
        separator_sampling_time=900,
    )
    # Extract flowrate information from reference data
    embeddings_aggregated_with_reference, references_aggregated_to_embeddings = (
        aggregation_parameters.apply_to_embeddings(
            data=embeddings,
            reference_flowdata=references,
        )
    )

    pval_threshold = 0.05
    correlation_dict = {}

    for phase, phase_reference in references_aggregated_to_embeddings.items():
        embeddings_array = np.array(
            [emb.embedding_data for emb in embeddings_aggregated_with_reference[phase]]
        )
        correlation_dict[phase] = {"corr": [], "pval": []}
        flowrates = np.array([ref.flowrate for ref in phase_reference])
        for idx in range(embeddings_array.shape[1]):
            corr, pval = pearsonr(flowrates, embeddings_array[:, idx])
            correlation_dict[phase]["pval"].append(pval)
            if pval > pval_threshold:
                correlation_dict[phase]["corr"].append(0)
            else:
                correlation_dict[phase]["corr"].append(corr)

    return correlation_dict


def evaluate_stepsize(embeddings: list[Embedding]) -> float:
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


def evaluate_clusters(
    embeddings: list[Embedding],
    references: dict[str, list[FlowData]],
    k_min: int = 2,
    k_max_total: int = 10,
) -> tuple[dict[str, int], np.ndarray, dict[str, np.ndarray]]:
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
        with parallel_backend("loky", n_jobs=1):  # Forcing n_jobs=1 grants more stability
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
            with parallel_backend("loky", n_jobs=1):  # Forcing n_jobs=1 grants more stability
                kmeans = MiniBatchKMeans(n_clusters=k, random_state=42)
                klabels = kmeans.fit_predict(flowrates.reshape(-1, 1))
                key_labels.append(klabels)
                silhouette_scores.append(silhouette_score(flowrates.reshape(-1, 1), klabels))

        # Number of clusters as k with maximum silhouette score
        num_clusters_dict[key] = k_values[np.argmax(silhouette_scores)]
        reference_labels[key] = key_labels[np.argmax(silhouette_scores)]

    return num_clusters_dict


def evaluate_pca(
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
    pca.fit(full_embedding)
    explained_var_ratio = pca.explained_variance_ratio_

    weighted_sum = np.sum(
        explained_var_ratio * np.linspace(1, explained_var_ratio.size, explained_var_ratio.size)
    ) / np.sum(explained_var_ratio)
    weighted_sum /= explained_var_ratio.size

    return weighted_sum
