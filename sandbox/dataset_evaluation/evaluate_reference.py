"""
Script to evaluate dataset with embeddings and separator reference data.
"""

import os
from datetime import datetime, timezone

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.autocalibration.ops.reference_filtering import (
    detect_median_outliers,
    detect_temporal_outliers,
)
from flowanalyzer.data.configs import (
    LoadReferencesConfig,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import get_datetime


def load_dataset(
    reference_storage: DataStorage,
    reference_config: LoadReferencesConfig,
    start_time: float,
    stop_time: float,
):
    """
    Loads embeddings and reference data using flowanalyzer functions

    Args:
        reference_storage (DataStorage): The data storage instance to load reference data from.
        reference_config (LoadReferencesConfig): The configuration for loading reference data.
        start_time (float): Start time for loading reference data.
        stop_time (float): Stop time for loading reference data.

    Returns:
        tuple: A tuple containing the loaded embeddings and reference data.

    """

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time,
        stop_time=stop_time,
    )

    return reference_data


if __name__ == "__main__":
    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-08-26 12:00:00"
    stop_time = "2025-09-30 00:00:00"

    data_path = get_joined_path(reference_output_base_path, [separator_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        filter_str="Foster",
    )

    start_time = (
        datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    )
    stop_time = (
        datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    )

    reference_data = load_dataset(
        reference_storage, reference_config, start_time=start_time, stop_time=stop_time
    )

    reference_arrays = {
        phase: np.array([ref.flowrate for ref in phase_reference])
        for phase, phase_reference in reference_data.items()
    }
    reference_timestamps = {
        phase: np.array([ref.timestamp for ref in phase_reference])
        for phase, phase_reference in reference_data.items()
    }

    plt.figure()
    for idx, (phase, phase_reference_array) in enumerate(reference_arrays.items()):
        ax = plt.subplot(3, 1, idx + 1)

        phase_reference_timestamps = reference_timestamps[phase]
        ax.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            marker=".",
            color="tab:orange",
            linestyle="",
        )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.set_ylabel("Reference [m³/h]", color="tab:orange")
        ax.set_title(f"Raw: Phase {phase}")
        ax.set_xlabel("Time")

    plt.tight_layout()

    temporal_outliers = {
        phase: detect_temporal_outliers(time=reference_timestamps[phase])
        for phase, reference_array in reference_arrays.items()
    }
    reference_arrays = {
        phase: reference_array[~temporal_outliers[phase]]
        for (phase, reference_array) in reference_arrays.items()
    }
    reference_timestamps = {
        phase: np.array(reference_timestamps[phase])[~temporal_outliers[phase]]
        for (phase, _) in reference_arrays.items()
    }

    plt.figure()
    for idx, (phase, phase_reference_array) in enumerate(reference_arrays.items()):
        ax = plt.subplot(3, 1, idx + 1)

        phase_reference_timestamps = reference_timestamps[phase]
        ax.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            marker=".",
            color="tab:orange",
            linestyle="",
        )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.set_ylabel("Reference [m³/h]", color="tab:orange")
        ax.set_title(f"temp_cleaned: Phase {phase}")
        ax.set_xlabel("Time")

    plt.tight_layout()

    outliers = {
        phase: detect_median_outliers(np.squeeze(reference_array), window_size=4 * 24)
        for phase, reference_array in reference_arrays.items()
    }
    reference_arrays = {
        phase: reference_array[~outliers[phase]]
        for (phase, reference_array) in reference_arrays.items()
    }
    reference_timestamps = {
        phase: np.array(reference_timestamps[phase])[~outliers[phase]]
        for (phase, _) in reference_arrays.items()
    }
    plt.figure()
    for idx, (phase, phase_reference_array) in enumerate(reference_arrays.items()):
        ax = plt.subplot(3, 1, idx + 1)

        phase_reference_timestamps = reference_timestamps[phase]
        ax.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            marker=".",
            color="tab:orange",
            linestyle="",
        )
        date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
        ax.xaxis.set_major_formatter(date_format)
        ax.set_ylabel("Reference [m³/h]", color="tab:orange")
        ax.set_title(f"medfilt: Phase {phase}")
        ax.set_xlabel("Time")

    plt.tight_layout()

    plt.show()
