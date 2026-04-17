


import os

from datetime import datetime, timezone

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.dates as mdates
import numpy as np
from flowanalyzer.changepoint_detection.change_point_detection import change_point_detection
from flowanalyzer.changepoint_detection.config import DetectionParams
from flowanalyzer.data.configs import LoadReferencesConfig
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.preprocess_reference.core.changepoints import cluster_changepoints_by_time, detect_change_points
from sandbox.dataset_evaluation.ops.data import load_reference_data
from sandbox.dataset_evaluation.ops.utils import get_datetime



if __name__ == "__main__":
    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    filtered_reference = True

    start_time = "2025-10-01 00:00:00"
    stop_time = "2025-12-01 00:00:00"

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

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time,
        stop_time=stop_time,
    )
    reference_arrays_ = {
        phase: np.array([ref.flowrate for ref in phase_reference])
        for phase, phase_reference in reference_data.items()
    }
    reference_timestamps = {
        phase: np.array([ref.timestamp for ref in phase_reference])
        for phase, phase_reference in reference_data.items()
    }

    reference_arrays = []
    timestamp_arrays = []
    for phase, timestamps in reference_timestamps.items():
        reference_arrays.append(reference_arrays_[phase])
        timestamp_arrays.append(timestamps)

    timestamps_max_diff = 60 * 60 * 6 # seconds
    timestamp_cluster_threshold = 60 *60 # seconds

    change_points_old = detect_change_points(
        timestamps_list=timestamp_arrays,
        signal_list=reference_arrays,
        timestamp_maxdiff_threshold=timestamps_max_diff,
        timestamp_cluster_threshold=timestamp_cluster_threshold,
    )


    detection_params = DetectionParams(
        ks_window=7,
        ks_alpha=0.05,
        min_size=1,
        return_all=True,
        model="rbf",
        timestamp_maxdiff_threshold=6 * 60 * 60,

    )

    change_points_per_phase = []
    for reference_array, timestamps in zip(reference_arrays, timestamp_arrays):
        cp, _ = change_point_detection(
            samples=reference_array,
            timestamps=timestamps,
            detect_params=detection_params,
        )
        change_points_per_phase.append([cp.get("timestamp") for cp in cp])
    change_points_new = [item for sublist in change_points_per_phase for item in sublist]
    change_points_new = np.sort(change_points_new)
    # change_points_new = cluster_changepoints_by_time(
    #     change_points_new, cluster_delta=timestamp_cluster_threshold, min_cluster_size=1
    # )


    fig, axs = plt.subplots(nrows=len(reference_arrays), ncols=1, figsize=(12, 8), sharex=True)
    date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
    old_style = {"color": "tab:red", "linestyle": "--", "linewidth": 2}
    new_style = {"color": "tab:blue", "linestyle": ":", "linewidth": 2}
    for idx, (reference_array, timestamps) in enumerate(zip(reference_arrays, timestamp_arrays)):
        
        ax = axs[idx]
        ax.xaxis.set_major_formatter(date_format)
        ax.plot(get_datetime(timestamps), reference_array, label="Reference", color="tab:orange")
        ax.set_title(f"Phase {idx+1}")
        ax.set_ylabel("Flowrate [m³/h]")
        ax.set_xlabel("Time")
        
        ax.grid(True, alpha=0.3)

        for ts in change_points_old:
            ax.axvline(x=get_datetime(np.array([ts])), **old_style)
        for ts in change_points_new:
            ax.axvline(x=get_datetime(np.array([ts])), **new_style)
        legend_handles = [
            Line2D([0], [0], color="tab:orange", linewidth=2, label="Reference"),
            Line2D([0], [0], label="Change Points (Old)", **old_style),
            Line2D([0], [0], label="Change Points (New)", **new_style),
        ]
        ax.legend(handles=legend_handles)
    fig.tight_layout()
    plt.show()