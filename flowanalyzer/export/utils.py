"""Utility functions used throughout the export pipeline."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck


def plot_differences_histogram(
    equality_checker: ArrayEqualityCheck,
    output_storage: DataStorage | None = None,
    file_path: Path | None = None,
    bins: int = 50,
    show: bool = False,
) -> plt.Figure | None:
    """Plot a histogram of the absolute differences between two arrays.

    Args:
        equality_checker (ArrayEqualityCheck): The equality checker instance containing
            the original and target arrays.
        output_storage (DataStorage | None): The data storage to save the plot to.
            If None, the plot is not saved.
        file_path (Path | None): The file path within the data storage to save the plot to.
            Required if output_storage is provided.
        bins (int): Number of bins for the histogram.
        show (bool): Whether to display the plot or not. If False, the plot will be closed after
        saving and None is returned.

    Returns:
        plt.Figure | None: The matplotlib figure containing the histogram if show is True,
        otherwise None.
    """

    figure = equality_checker.visualize_difference_distribution(bins=bins)

    if output_storage is not None and file_path is not None:
        with output_storage.open_write_stream(file_path) as buffer:
            figure.savefig(buffer, format="png", dpi=300)

    if not show:
        plt.close(figure)
        return None

    plt.show()
    return figure


def plot_embedding_equality_matrix(
    equality_checker: ArrayEqualityCheck,
    torch_embeddings: np.ndarray,
    output_storage: DataStorage | None = None,
    file_path: Path | None = None,
    show: bool = False,
):
    """Plot the equality matrix for embeddings comparison between torch and ONNX models.

    Args:
        equality_checker (ArrayEqualityCheck): The equality checker instance containing
        the equality matrix and tolerance information.
        torch_embeddings (np.ndarray): The numpy array containing the torch embeddings. Required to
            determine embedding dimensions.
        output_storage (DataStorage | None): The data storage to save the plot to.
            If None, the plot is not saved.
        file_path (Path | None): The file path within the data storage to save the plot to.
            Required if output_storage is provided.
        show (bool): Whether to display the plot or not. If False, the plot will be closed after
        saving and None is returned.
    Returns:
        plt.Figure | None: The matplotlib figure containing the equality matrix
        if show is True, otherwise None.
    """
    equality_matrix = equality_checker.get_two_dimensional_equality_matrix()
    embedding_dim, total_length = get_embedding_dimensions(torch_embeddings)

    figure = plt.figure(figsize=(10, 8))
    im = plt.imshow(equality_matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    # Set integer ticks for both axes
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins="auto"))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins="auto"))

    add_vertical_lines(
        ax=ax,
        segment=embedding_dim,
        total_length=total_length,
    )

    add_horizontal_lines(
        ax=ax,
        segment=1,
        total_length=equality_matrix.shape[0],
    )

    # Add colorbar with custom label
    cbar = plt.colorbar(im)
    cbar.set_label("Equality (True=1, False=0)")
    # Add tolerance information to the title
    title = "Equality Matrix for torch vs ONNX Embeddings\n"
    title += f"Absolute Tolerance: {equality_checker.absolute_tolerance:.2e}"
    title += f", Relative Tolerance: {equality_checker.relative_tolerance:.2e}"
    plt.title(title)
    plt.xlabel("Embedding Dimension Indices")
    plt.ylabel("Embedding Sample Indices")
    figure.tight_layout()

    if output_storage and file_path:
        with output_storage.open_write_stream(file_path) as buffer:
            figure.savefig(buffer, format="png", dpi=300)

    if not show:
        plt.close(figure)
        return None

    plt.show()
    return figure


def get_embedding_dimensions(torch_embeddings: np.ndarray) -> tuple[int, int]:
    """Get the number of embeddings and embedding dimension from the torch embeddings array.

    Args:
        torch_embeddings (np.ndarray): The numpy array containing the torch embeddings.

    Returns:
        tuple[int, int]: A tuple containing the embedding dimension
        and total length of embeddings from all BScan channels concatenated.
    """

    embedding_dim = torch_embeddings.shape[-1]
    total_length = len(torch_embeddings.reshape(torch_embeddings.shape[0], -1)[0])
    return embedding_dim, total_length


def add_vertical_lines(
    ax: plt.Axes,
    segment: int,
    total_length: int,
):
    """Add vertical dashed lines to a matplotlib Axes at multiples of segment length
    within total length.

    Args:
        ax (plt.Axes): The matplotlib Axes to add the lines to.
        segment (int): The segment length for the lines.
        total_length (int): The total length of the data in x direction.
    """

    for multiple in range(1, total_length // segment + 1):
        x_position = multiple * segment
        if x_position < total_length:
            ax.axvline(x=x_position, color="black", linestyle="--", alpha=0.6, linewidth=1)


def add_horizontal_lines(
    ax: plt.Axes,
    segment: int,
    total_length: int,
):
    """Add horizontal dashed lines to a matplotlib Axes at each multiple of the segment length
    within total length.

    Args:
        ax (plt.Axes): The matplotlib Axes to add the lines to.
        segment (int): The segment length for the lines.
        total_length (int): The total length of the data in y direction.
    """

    for multiple in range(1, total_length // segment + 1):
        y_position = multiple * segment
        if y_position < total_length:
            ax.axhline(y=y_position, color="black", linestyle="--", alpha=0.6, linewidth=1)
