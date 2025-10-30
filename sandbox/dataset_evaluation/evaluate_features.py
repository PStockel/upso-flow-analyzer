"""
Script to evaluate dataset with embeddings and separator reference data.
"""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.configs import (
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_features,
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import get_datetime, timebased_movmean


def load_dataset(
    reference_storage: DataStorage,
    reference_config: LoadReferencesConfig,
    feature_storage: DataStorage,
    feature_config: LoadEmbeddingsConfig,
):
    """
    Loads embeddings and reference data using flowanalyzer functions

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        reference_config (LoadReferencesConfig): The configuration for loading reference data.
        embedding_storage (DataStorage): The data storage instance to load embedding data from.
        embedding_config (LoadEmbeddingsConfig): The configuration for loading embedding data.

    Returns:
        tuple: A tuple containing the loaded embeddings and reference data.

    """
    features = load_features(feature_storage, feature_config)

    start_time = features[0].timestamp
    stop_time = features[-1].timestamp

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time,
        stop_time=stop_time,
    )

    return features, reference_data


if __name__ == "__main__":
    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-09-01 12:00:00"
    stop_time = "2025-09-10 00:00:00"

    data_path = get_joined_path(reference_output_base_path, [separator_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        filter_str="Foster",
    )

    data_path = get_joined_path(input_base_path, [sensor_id, experiment_id])
    feature_storage = create_data_storage(data_path)
    embedding_config = LoadEmbeddingsConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=False,
    )

    features, reference_data = load_dataset(
        reference_storage, reference_config, feature_storage, embedding_config
    )

    feature_timestamps = [f.timestamp for f in features]
    feature_dict = {
        "liquid_velocity": np.array([f.doppler_features["liquid_velocity"] for f in features]),
        "doppler_validity": np.array([f.doppler_features["validity_factor"] for f in features]),
        "direct_signal_mean": np.array([f.direct_signal_features["mean"] for f in features]),
        "direct_signal_std": np.array([f.direct_signal_features["std"] for f in features]),
        "direct_signal_peak_frequency": np.array(
            [f.direct_signal_features["spectral_peak_freq"] for f in features]
        ),
        "direct_signal_peak_magnitude": np.array(
            [f.direct_signal_features["spectral_peak_values"] for f in features]
        ),
    }

    for feature_name, feature_array in feature_dict.items():
        plt.figure()
        if feature_array.ndim > 1:
            for dim in range(feature_array.shape[1]):
                plt.plot(
                    get_datetime(feature_timestamps),
                    timebased_movmean(
                        np.squeeze(feature_timestamps),
                        np.squeeze(feature_array[:, dim]),
                        60 * 5,
                    ),
                    label=f"{feature_name}_dim{dim}",
                )
        else:
            plt.plot(
                get_datetime(feature_timestamps),
                timebased_movmean(
                    np.squeeze(feature_timestamps), np.squeeze(feature_array), 60 * 5
                ),
                label=feature_name,
            )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        plt.gca().xaxis.set_major_formatter(date_format)
        plt.gca().set_xlabel("Time")
        plt.gca().set_title(feature_name)

    plt.figure()
    for idx, (phase, phase_reference) in enumerate(reference_data.items()):
        ax = plt.subplot(3, 1, idx + 1)

        phase_reference_array = [ref.flowrate for ref in phase_reference]
        phase_reference_timestamps = [ref.timestamp for ref in phase_reference]
        ax.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            "tab:orange",
        )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.set_ylabel("Reference [m³/h]", color="tab:orange")
        ax.set_title(f"Phase {phase}")
        ax.set_xlabel("Time")

    plt.tight_layout()

    plt.show()
