"""
Script to evaluate timestamp distributions of BScans and embeddings.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.configs import EmatSensorFilesConfig

from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_bscan_timestamps,
    load_embedding_timestamps,
)



if __name__ == "__main__":
    LOAD_BSCAN_TIMESTAMPS = True

    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"

    bscan_base_path = os.getenv("INPUT_DATA_LOCATION")
    embedding_base_path = os.getenv("OUTPUT_DATA_LOCATION")

    start_time = "2025-09-03 12:00:00"
    stop_time = "2025-09-03 13:00:00"

    data_path = get_joined_path(data_path=bscan_base_path, 
                                subfolders=[sensor_id, "wf", experiment_id])
    bscan_storage = create_data_storage(data_path)
    bscan_config = EmatSensorFilesConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    data_path = get_joined_path(data_path=embedding_base_path, 
                                subfolders=[sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = EmatSensorFilesConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    embedding_timestamps = load_embedding_timestamps(data_storage=embedding_storage,
                                                     config=embedding_config)
    if LOAD_BSCAN_TIMESTAMPS:
        bscan_timestamps = load_bscan_timestamps(data_storage=bscan_storage,
                                                 config=bscan_config)
        bscan_timestamps = np.array(bscan_timestamps)
        bscan_timediffs = np.diff(bscan_timestamps)

    embedding_timestamps = np.array(embedding_timestamps)
    embedding_timediffs = np.diff(embedding_timestamps)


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
