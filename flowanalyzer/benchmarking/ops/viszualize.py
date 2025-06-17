"""Visualizes the results of the benchmarking."""

from os.path import join

import numpy as np
from matplotlib import pyplot as plt


def plot_results(phase_stats: dict[str, dict], output_dir: str):
    """
    Visualizes the results of the benchmarking. The method loops through the list of dictionaries
    of the individual model results and calls the method add_frequency_stats_plot on each
    dictionary.

    Args:
        phase_stats (dict): dictionary of the phase statistics
    """

    for cur_phase_name, cur_phase_stats in phase_stats.items():
        fig, axis = plt.subplots(5, 1, figsize=(15, 9))
        add_frequency_stats_plot(frequency_stats=cur_phase_stats, axis=axis)
        plt.tight_layout()
        output_phase_name = cur_phase_name.lower().split("[")[0].strip().replace(" ", "_")
        plt.savefig(join(output_dir, f"vizualization_{output_phase_name}.png"))


def add_frequency_stats_plot(frequency_stats: dict[str, np.ndarray], axis):
    """
    Visualizes the results of a single model.

    Args:
        frequency_stats (dict[str, np.ndarray]):
            Dictionary with evaluation metrics (e.g., 'stats', 'pvalues', 'rms_errors', etc.).
        axis (np.ndarray):
            Array of matplotlib axis objects for the plots.
    """
    stats_values = np.array(list(frequency_stats["stats"].values()))
    axis[0].plot(stats_values, "--o", label="Model")
    axis[0].set_xlabel("Time period")
    axis[0].set_ylabel("Pearson Correlation [a.u.]")
    axis[0].set_ylim([np.min(stats_values) - 0.1, np.max(stats_values) + 0.1])
    axis[0].set_xticks([i + 1 for i in range(len(frequency_stats["stats"]))])
    axis[0].set_xticklabels(list(frequency_stats["stats"].keys()))
    axis[0].grid(True)
    axis[0].legend(loc="upper right")

    axis[1].plot(
        (np.array(list(frequency_stats["pvalues"].values())) + np.finfo(float).eps),
        "--o",
        label="Model",
    )
    # Add compute precision line as reference
    axis[1].plot(
        [0, 5],
        [np.log10(np.finfo(float).eps), np.log10(np.finfo(float).eps)],
        "--",
        label="Compute precision",
        color="grey",
    )
    axis[1].set_xlabel("Time period")
    axis[1].set_ylabel("p-Values [log10]")
    axis[1].set_xticks([i + 1 for i in range(len(frequency_stats["pvalues"].keys()))])
    axis[1].set_xticklabels(frequency_stats["pvalues"].keys())
    axis[1].grid(True)
    axis[1].legend(loc="upper right")

    add_metric_plot_to_axis(
        axis[2], frequency_stats["rms_errors"], "Time period", "Norm. RMS Error [rel.]"
    )
    add_metric_plot_to_axis(
        axis[3], frequency_stats["mean_errors"], "Time period", "Norm. Mean Error [rel.]"
    )
    add_metric_plot_to_axis(
        axis[4],
        frequency_stats["max_errors"],
        "Time period",
        "Norm. Max. Diff. [rel.]",
        yscale="log",
    )


def add_metric_plot_to_axis(axis, data_dict, xlabel, ylabel, yscale=None):
    """
    Plots the values from data_dict on the given axis and sets axis labels and ticks.

    Args:
        axis (matplotlib.axes.Axes): The axis to plot on.
        data_dict (dict): Dictionary with values for the y-axis.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
        yscale (str, optional): Scale of the y-axis (e.g., 'log'). Default: None.
    """
    axis.plot(list(data_dict.values()), "--o", label="Model")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_xticks([i + 1 for i in range(len(data_dict))])
    axis.set_xticklabels(list(data_dict.keys()))
    axis.grid(True)
    axis.legend(loc="upper right")
    if yscale:
        axis.set_yscale(yscale)
