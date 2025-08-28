"""
Script to evaluate dataset with embeddings and separator reference data.
"""

import os
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.data.configs import (
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.ops.aggregation import aggregate_fingerprint_to_reference
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import load_embeddings, load_reference_data
from sandbox.dataset_evaluation.ops.utils import get_datetime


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

    reference_data = load_reference_data(
        reference_storage=reference_storage, config=reference_config, embeddings_loaded=embeddings
    )

    return embeddings, reference_data


if __name__ == "__main__":
    sensor_id = "rofm-emat-n01-0008"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    data_path = get_joined_path(reference_output_base_path, [separator_id, "pipeline_results"])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        reference_file_pattern="Foster",
    )

    data_path = get_joined_path(input_base_path, [sensor_id, separator_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = LoadEmbeddingsConfig(
        start_time="2025-07-01 00:00:00",
        stop_time="2025-07-30 23:59:00",
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=False,
    )

    embeddings, reference_data = load_dataset(
        reference_storage, reference_config, embedding_storage, embedding_config
    )

    separation_timestamps = [
        datetime.strptime("2025-07-16 12:00:00", "%Y-%m-%d %H:%M:%S"),
        datetime.strptime("2025-07-23 18:00:00", "%Y-%m-%d %H:%M:%S"),
    ]
    embedding_timestamps = [emb.timestamp for emb in embeddings]
    embedding_array = [emb.embedding_data for emb in embeddings]
    plt.figure()
    for idx, (phase, phase_reference) in enumerate(reference_data.items()):
        ax1 = plt.subplot(3, 1, idx + 1)
        ax2 = ax1.twinx()

        ax1.plot(get_datetime(embedding_timestamps), np.squeeze(embedding_array)[:, 0], "g-")

        phase_reference_array = [ref.flowrate for ref in phase_reference]
        phase_reference_timestamps = [ref.timestamp for ref in phase_reference]
        ax2.plot(get_datetime(phase_reference_timestamps), np.squeeze(phase_reference_array), "b-")
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax1.xaxis.set_major_formatter(date_format)
        ax1.set_ylabel("Embedding", color="g")
        ax2.set_ylabel("Reference", color="b")
        ax1.set_title(f"Phase {phase}")
        ax1.set_xlabel("Time")
        for ts in separation_timestamps:
            ax1.axvline(x=ts, color="r", linestyle="--")
    plt.tight_layout()

    embeddings_aggregated, reference_aggregated = aggregate_fingerprint_to_reference(
        embeddings,
        reference_data,
        separator_sampling_time=900,
        aligned_timestamps_between_phases=False,
        combine_to_liquid=False,
    )

    num_embeddings = len(embeddings)
    num_aggregated_embeddings = [len(embeddings) for embeddings in embeddings_aggregated.values()]
    num_references = [len(references) for references in reference_data.values()]
    total_duration_in_sec = (
        datetime.strptime(embedding_config.stop_time, "%Y-%m-%d %H:%M:%S")
        - datetime.strptime(embedding_config.start_time, "%Y-%m-%d %H:%M:%S")
    ).total_seconds()
    num_embeddings_expected = total_duration_in_sec / (66.57 / 2)
    num_aggregated_embeddings_expected = total_duration_in_sec / 900

    print(f"Number of embeddings: {num_embeddings}")
    print(f"Number of embeddings expected: {num_embeddings_expected}")
    print(f"Percentage of embeddings present: {num_embeddings / num_embeddings_expected * 100} ")

    print(f"Number of references: {num_references}")
    print(f"Number of aggregated embeddings: {num_aggregated_embeddings}")
    print(f"Number of aggregated embeddings expected: {num_aggregated_embeddings_expected}")
    print(
        f"Percentage of aggregated embeddings present: "
        f"{np.array(num_aggregated_embeddings) / num_aggregated_embeddings_expected * 100} "
    )

    plt.figure()
    for idx, (phase, phase_embeddings) in enumerate(embeddings_aggregated.items()):
        ax1 = plt.subplot(3, 1, idx + 1)
        ax2 = ax1.twinx()
        phase_embedding_timestamps = [emb.timestamp for emb in phase_embeddings]
        phase_embedding_array = [emb.embedding_data for emb in phase_embeddings]
        ax1.plot(
            get_datetime(phase_embedding_timestamps), np.squeeze(phase_embedding_array)[:, 0], "g-"
        )

        phase_reference_array = [ref.flowrate for ref in reference_aggregated[phase]]
        phase_reference_timestamps = [ref.timestamp for ref in reference_aggregated[phase]]
        ax2.plot(get_datetime(phase_reference_timestamps), np.squeeze(phase_reference_array), "b-")

        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax1.xaxis.set_major_formatter(date_format)
        ax1.set_ylabel("Embedding", color="g")
        ax2.set_ylabel("Reference", color="b")
        ax1.set_title(f"Phase {phase}")
        ax1.set_xlabel("Time")
        for ts in separation_timestamps:
            ax1.axvline(x=ts, color="r", linestyle="--")
    plt.tight_layout()
    plt.show()

    awef = 0
