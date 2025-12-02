"""
Script to evaluate timestamp distributions of BScans and embeddings.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.configs import (
    EmatSensorFilesConfig,
    LoadEmbeddingsConfig,
    LoadMeasurementsConfig,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_bscan_timestamps,
    load_embedding_timestamps,
)


def load_timestamps(
    bscan_storage: DataStorage,
    bscan_config: LoadMeasurementsConfig,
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

    return embedding_timestamps, bscan_timestamps


if __name__ == "__main__":
    LOAD_BSCAN_TIMESTAMPS = False

    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"

    bscan_base_path = os.getenv("INPUT_DATA_LOCATION")
    embedding_base_path = os.getenv("OUTPUT_DATA_LOCATION")

    start_time = "2025-09-01 12:00:00"
    stop_time = "2025-09-05 16:00:00"

    data_path = get_joined_path(bscan_base_path, [sensor_id, "wf", experiment_id])
    bscan_storage = create_data_storage(data_path)
    bscan_config = EmatSensorFilesConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    data_path = get_joined_path(embedding_base_path, [sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = LoadEmbeddingsConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=False,
    )

    embedding_timestamps = load_embedding_timestamps(embedding_storage, embedding_config)
    if LOAD_BSCAN_TIMESTAMPS:
        bscan_timestamps = load_bscan_timestamps(bscan_storage, bscan_config)

    embedding_timestamps = np.array(embedding_timestamps)
    bscan_timestamps = np.array(bscan_timestamps)

    embedding_timediffs = np.diff(embedding_timestamps)
    bscan_timediffs = np.diff(bscan_timestamps)

    if LOAD_BSCAN_TIMESTAMPS:
        plt.figure()
        plt.subplot(1, 2, 1)
        counts, bins = np.histogram(embedding_timediffs, bins=50)
        plt.stairs(counts, bins)
        plt.title("Embedding time differences")
        plt.xlabel("Time difference [s]")
        plt.subplot(1, 2, 2)
        counts, bins = np.histogram(bscan_timediffs, bins=50)
        plt.stairs(counts, bins)
        plt.title("BScan time differences")
        plt.xlabel("Time difference [s]")
    else:
        plt.figure()
        counts, bins = np.histogram(embedding_timediffs, bins=50)
        plt.stairs(counts, bins)
        plt.title("Embedding time differences")
        plt.xlabel("Time difference [s]")

    plt.show()
