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
    load_embeddings,
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import get_datetime, timebased_movmean


def load_dataset(
    reference_storage: DataStorage,
    reference_config: LoadReferencesConfig,
    embedding_storage: DataStorage,
    embedding_config: LoadEmbeddingsConfig,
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
    embeddings = load_embeddings(embedding_storage, embedding_config)

    start_time = embeddings[0].timestamp
    stop_time = embeddings[-1].timestamp

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time,
        stop_time=stop_time,
    )

    return embeddings, reference_data


if __name__ == "__main__":
    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-08-22 00:00:00"
    stop_time = "2025-09-30 00:00:00"

    data_path = get_joined_path(reference_output_base_path, [separator_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        filter_str="Foster",
    )

    data_path = get_joined_path(input_base_path, [sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = LoadEmbeddingsConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=False,
    )

    embeddings, reference_data = load_dataset(
        reference_storage, reference_config, embedding_storage, embedding_config
    )

    embedding_timestamps = [emb.timestamp for emb in embeddings]
    embedding_array = np.squeeze(np.array([emb.embedding_data for emb in embeddings])).reshape(
        (len(embeddings), -1)
    )

    plt.figure()
    plt.plot(
        get_datetime(embedding_timestamps),
        timebased_movmean(
            np.squeeze(embedding_timestamps), np.squeeze(embedding_array)[:, 0], 60 * 5
        ),
        "g-",
    )
    date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
    plt.gca().xaxis.set_major_formatter(date_format)
    plt.gca().set_xlabel("Time")
    plt.gca().set_title("Embedding values over time")
    plt.title(f"embedding value {0}")

    plt.figure()
    for idx, (phase, phase_reference) in enumerate(reference_data.items()):
        ax1 = plt.subplot(3, 1, idx + 1)
        ax2 = ax1.twinx()

        ax1.plot(get_datetime(embedding_timestamps), np.squeeze(embedding_array)[:, 0], "g-")

        phase_reference_array = [ref.flowrate for ref in phase_reference]
        phase_reference_timestamps = [ref.timestamp for ref in phase_reference]
        ax2.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            "tab:orange",
        )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax1.xaxis.set_major_formatter(date_format)
        ax1.set_ylabel("Embedding", color="g")
        ax2.set_ylabel("Reference [m³/h]", color="tab:orange")
        ax1.set_title(f"Phase {phase}")
        ax1.set_xlabel("Time")

    plt.tight_layout()

    plt.show()
