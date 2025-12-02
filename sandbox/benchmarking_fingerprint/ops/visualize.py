"""A module to visualize the fingerprint benchmark results for FlowAnalyzer."""

import io
import logging
from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes._axes import Axes
from matplotlib.figure import Figure

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.utils.filenames import Dirnames, Filenames
from sandbox.benchmarking_fingerprint.ops.model_benchmark import flatten_dict


def visualize_benchmark_results(  # noqa: PLR0913
    benchmark_results: dict[str, dict[str, float]],
    transformed_embeddings: np.ndarray,
    embedding_labels: np.ndarray,
    explained_var_ratio: np.ndarray,
    weighted_sum: float,
    references: dict[str, np.ndarray],
    data_storage: DataStorage,
    subdir: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
):
    """
    Visualize and save the evaluation results to a file.

    Args:
        benchmark_results: Dictionary containing the benchmark
            results to save.
        transformed_embeddings: PCA-transformed embeddings
        embedding_labels: Cluster labels of embeddings
        explained_var_ratio: Explained variance ratio of PCA
        weighted_sum: Weighted sum of explained variance ratio

        references: Reference data
        data_storage: DataStorage object to handle the saving of the results.
        subdir (Optional[str | Path]): Subdirectory where the results should be saved.
            E.G. Job_name of dagster run. Optional defaults to empty string.
        logger: A logger object to use for logging messages.
    """

    fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(8, 8))

    plot_bars(benchmark_results=benchmark_results, ax=ax[0][0])
    plot_explained_variance(
        explained_var_ratio=explained_var_ratio, weighted_sum=weighted_sum, ax=ax[0][1]
    )
    plot_scatter_2d(
        data_x=transformed_embeddings[:, 0],
        data_y=transformed_embeddings[:, 1],
        labels=embedding_labels,
        ax=ax[1][0],
        title="Embedding data",
    )

    for key, flowdata_list in references.items():
        timestamps = np.array([flowdata.timestamp for flowdata in flowdata_list])
        flowrates = np.array([flowdata.flowrate for flowdata in flowdata_list])

        plot_references(
            data_x=timestamps, data_y=flowrates, ax=ax[1][1], label=key, title="References"
        )

    # Layout adjustment
    plt.tight_layout()

    # Save the figure
    save_plot_results(fig=fig, data_storage=data_storage, subdir=subdir, logger=logger)


def plot_bars(benchmark_results: dict[str, Union[dict | str]], ax: Axes):
    """
    Visualize the benchmark results with a bar plot.

    Args:
        benchmark_results: Dictionary containing the benchmark
                results to save.
        ax: Axes object of plot figure.
    """

    benchmark_results_flatten = flatten_dict(benchmark_results)

    # Define the bar labels and values
    labels = [
        "Trajectory",
        *[key for key, _ in benchmark_results_flatten.items() if "corr_emb_ref" in key],
        *[
            key
            for key, _ in benchmark_results_flatten.items()
            if ("corr_flow_ref" in key and "correlation" in key)
        ],
    ]
    values = [
        benchmark_results["stepsize_score"],
        *[value for key, value in benchmark_results_flatten.items() if "corr_emb_ref" in key],
        *[
            value
            for key, value in benchmark_results_flatten.items()
            if ("corr_flow_ref" in key and "correlation" in key)
        ],
    ]

    positions = [0]
    current_value = 1.0
    for _ in [key for key, _ in benchmark_results_flatten.items() if "corr_emb_ref" in key]:
        positions.append(current_value)
        current_value += 0.5
    current_value += 0.5  # Add offset before starting the next list
    for _ in [
        key
        for key, _ in benchmark_results_flatten.items()
        if ("corr_flow_ref" in key and "correlation" in key)
    ]:
        positions.append(current_value)
        current_value += 0.5

    colors = plt.cm.Set1(np.linspace(0, 1, len(values)))

    # Plot each bar individually with its own label and color
    for pos, val, label, color in zip(positions, values, labels, colors):
        ax.bar(pos, val, color=color, label=label, width=0.5)
    ax.set_xticklabels([])
    ax.set_xlabel("Metrics")
    ax.set_ylabel("Values [a.u.]")
    ax.grid(True)
    ax.legend()


def plot_explained_variance(
    explained_var_ratio: np.ndarray, weighted_sum: float, ax: np.ndarray[Axes]
):
    """
    Visualize the explained variance ratio and the cummulative sum.

    Args:
        explained_var_ratio: Explained variance ratio of PCA.
        weighted_sum: Weighted sum of explained variance ratio
        ax: Axes object of plot figure.
    """

    # Cumulative explained variance
    cumulative_var = explained_var_ratio.cumsum()

    components = np.linspace(0, explained_var_ratio.size - 1, explained_var_ratio.size)

    ax.plot(components, explained_var_ratio, label="Explained variance ratio")
    ax.plot(components, cumulative_var, label="Cumsum")
    ax.plot([weighted_sum, weighted_sum], [1e-9, 1e9], "--k", label="Weighted sum")
    ax.set_xlabel("Component [#]")
    ax.set_ylabel("Explained variance [a.u.]")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.0)
    ax.grid(True)
    ax.legend()


def plot_references(
    data_x: np.ndarray, data_y: np.ndarray, ax: np.ndarray[Axes], label: str = "", title: str = ""
):
    """
    Visualize the data with a plot in 1D.

    Args:
        data_x: Data (x-axis) of scattered points
        data_y: Data (y-axis) of scattered points
        ax: Axes object of plot figure.
        label: Label for legend
        title: Title of plot
    """

    ax.plot(data_x, data_y, "--o", label=label)
    ax.set_xlabel("Timestamp [unixs]")
    ax.set_ylabel("Reference [a.u.]")

    ax.grid(True)
    legend = ax.legend(title=title)
    legend.get_title().set_fontweight("bold")


def plot_scatter_2d(
    data_x: np.ndarray, data_y: np.ndarray, labels: np.ndarray, ax: np.ndarray[Axes], title=""
):
    """
    Visualize the data with a scatter plot in 2D.

    Args:
        data_x: Data (x-axis) of scattered points
        data_y: Data (y-axis) of scattered points
        labels: Cluster labels of data
        ax: Axes object of plot figure.
        title: Title of scatter plot
    """

    for cluster_id in np.unique(labels):
        cluster_points_x = data_x[labels == cluster_id]
        cluster_points_y = data_y[labels == cluster_id]

        ax.scatter(cluster_points_x, cluster_points_y, label=f"Cluster #{cluster_id}")

    ax.set_xlabel("PCA component #1 [a.u.]")
    ax.set_ylabel("PCA component #2 [a.u.]")
    ax.grid(True)
    legend = ax.legend(title=title)
    legend.get_title().set_fontweight("bold")


def save_plot_results(
    fig: Figure,
    data_storage: DataStorage,
    subdir: Optional[str | Path] = "",
    logger: Optional[logging.Logger] = None,
):
    """
    Save the benchmark results results to a file.

    Args:
        benchmark_results: Dictionary containing the benchmark
            results to save.
        data_storage (DataStorage): DataStorage object to handle the saving of the results.
        subdir: Subdirectory where the results should be saved.
              E.G. Job_name of dagster run. Optional defaults to empty string.
        logger: A logger object to use for logging messages.
    """

    filepath = Path(*[subdir, Dirnames.benchmark, Filenames.benchmark_plots])

    with io.BytesIO() as buffer:
        fig.savefig(buffer, format="png")
        buffer.seek(0)
        data_storage.mkdir(Path(filepath).parent, exist_ok=True)
        data_storage.put(filepath, buffer)
    if logger:
        logger.info(f"Benchmark plot results saved to: {filepath}")
