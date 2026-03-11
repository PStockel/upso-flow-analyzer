"""Module for plotting and visualization"""

import matplotlib.pyplot as plt
import mlflow
import numpy as np

from flowanalyzer.data.flow.feature import Feature


def log_features_plot(
    features: list[Feature],
    feature_key: str = "default",
    xlabel: str = "Timestamps",
    ylabel: str = "Feature value",
):
    """
    Plot the feature accessed by 'feature_key' variable. If the variable contains
    a single timeseries, it is viewed as a 2D ndarray.

    Args:
        features: List of feature objects
        feature_key: String of key to access feature values
        xlabel: String for x-axis label
        ylabel: String for y-axis label
    """

    # Unpack timestamps and features from list of feature objects to ndarray
    timestamps = np.array([feature.timestamp for feature in features])
    feature_values = np.array([feature.feature_dict[feature_key] for feature in features])

    # Number of timeseries in 'feature_values', e.g. for different sensors
    max_dims = feature_values.shape[-1] if feature_values.ndim > 1 else 1

    # Assure that feature values are at least of shape (n,1)
    feature_values_2d = feature_values.reshape(-1, max_dims)

    # Plot feature values
    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(12, 5))
    for dim_idx in range(max_dims):
        ax.plot(
            timestamps.astype("datetime64[s]"),
            feature_values_2d[:, dim_idx],
            label=f"Time series #{dim_idx}",
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(True)

    mlflow.log_figure(fig, artifact_file=f"{feature_key}.png")

    plt.close(fig)
