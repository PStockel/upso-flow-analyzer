"""
Script to evaluate gaslift dataset.
"""

import os
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import pandas as pd

from flowanalyzer.data.configs import (
    LoadReferencesConfig,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import load_gaslift_data


def load_dataset(
    reference_storage: DataStorage,
    reference_config: LoadReferencesConfig,
    start_time: float,
    stop_time: float,
):
    """
    Loads gaslift data using flowanalyzer functions

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        reference_config (LoadReferencesConfig): The configuration for loading reference data.
        start_time (float): Start time for loading reference data.
        stop_time (float): Stop time for loading reference data.

    Returns:
        dict[str, tuple[pd.Series, pd.Series]]: Dictionary containing (timestamps, values)
        for each gaslift attribute.

    """

    gaslift_data = load_gaslift_data(
        reference_storage=reference_storage,
        start_time=start_time,
        stop_time=stop_time,
        config=reference_config,
    )

    return gaslift_data


def plot_gaslift_data(gaslift_data: dict[str, tuple[pd.Series, pd.Series]]) -> None:
    """
    Plot multiple gaslift attribute series on separate subplots within one figure.

    Args:
        gaslift_data: dict where keys are attribute names and values are
                      tuples of (timestamps, values)
    """
    n_attrs = len(gaslift_data)
    if n_attrs == 0:
        print("No data to plot.")
        return

    fig, axes = plt.subplots(n_attrs, 1, figsize=(10, 3 * n_attrs), sharex=True)
    if n_attrs == 1:
        axes = [axes]  # Ensure iterable when there's only one subplot

    for ax, (attr, (times, values)) in zip(axes, gaslift_data.items()):
        ax.plot(times, values, marker="o", linestyle="-", ms=3)
        ax.set_title(f"{attr} vs Time")
        ax.grid(True)

    axes[-1].set_xlabel("Time")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    experiment_id = "03_Continental_ND"
    separator_id = "default_separator"

    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-08-22 12:00:00"
    stop_time = "2025-09-01 00:00:00"

    data_path = get_joined_path(reference_output_base_path, [separator_id, experiment_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        filter_str="foster",
    )

    start_time = (
        datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    )
    stop_time = (
        datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    )

    gaslift_data = load_dataset(
        reference_storage, reference_config, start_time=start_time, stop_time=stop_time
    )

    plot_gaslift_data(gaslift_data)
