"""
Script to evaluate dataset with flowestimation without having reference data.
"""

import os

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


from flowanalyzer.data.configs import EmatSensorFilesConfig
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_flowestimations,
)
from sandbox.dataset_evaluation.ops.utils import (
    detect_well_changes,
    get_datetime,
)

if __name__ == "__main__":
    # decider if CSV output files for incubation are generated
    GENERATE_CSV_OUTPUT = True

    sensor_id = "rofm-n01-0006"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-11-15 00:00:00"
    stop_time = "2025-12-01 00:00:00"

    data_path = get_joined_path(base_path=input_base_path, subfolders=[sensor_id, separator_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = EmatSensorFilesConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
    )

    flowdata = load_flowestimations(data_storage=embedding_storage, config=embedding_config)

    # train test separation timestamps (red dashed lines in plots)
    separation_timestamps = [
        # datetime.strptime("2025-09-22 01:00:00", "%Y-%m-%d %H:%M:%S"),
    ]

    num_phases = len(flowdata.keys())

    date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format

    fig_vol = plt.figure()
    fig_flow = plt.figure()
    for idx, (phase, phase_flowdata) in enumerate(flowdata.items()):
        phase_flowdata_timestamps = np.squeeze(
            np.array([flow.timestamp for flow in phase_flowdata])
        )
        phase_flowdata_array = np.squeeze(np.array([flow.flowrate for flow in phase_flowdata]))

        # calculate well change indexes for aggregated data
        well_change_idxs = detect_well_changes(timestamps=phase_flowdata_timestamps, 
                                               signals=[phase_flowdata_array])
        well_change_timestamps = phase_flowdata_timestamps[well_change_idxs]
        print(f"Detected well changes at timestamps {well_change_timestamps} for phase {phase}")

        well_change_idxs = np.insert(
            well_change_idxs, len(well_change_idxs), len(phase_flowdata_timestamps) - 1
        )

        ax_vol = fig_vol.add_subplot(num_phases, 1, idx + 1)
        ax_flow = fig_flow.add_subplot(num_phases, 1, idx + 1)
        for start_idx, stop_idx in zip(well_change_idxs[:-1], well_change_idxs[1:]):
            well_flowrates = phase_flowdata_array[start_idx:stop_idx]
            well_timestamps = phase_flowdata_timestamps[start_idx:stop_idx]

            well_volume = np.cumsum(
                well_flowrates * np.diff(well_timestamps, prepend=well_timestamps[0]) / 3600
            )

            ax_flow.plot(get_datetime(well_timestamps), np.squeeze(well_flowrates), "b")
            ax_vol.plot(get_datetime(well_timestamps), np.squeeze(well_volume), "b")

        ax_flow.xaxis.set_major_formatter(date_format)
        ax_flow.set_ylabel("Flowrate [m³/h]")
        ax_flow.set_title(f"Phase {phase}")
        ax_flow.set_xlabel("Time")
        ax_flow.legend(["Estimation"])

        ax_vol.xaxis.set_major_formatter(date_format)
        ax_vol.set_ylabel("Volume [m³]")
        ax_vol.set_title(f"Phase {phase}")
        ax_vol.set_xlabel("Time")
        ax_vol.legend(["Estimation"])
        for ts in separation_timestamps:
            ax_vol.axvline(x=ts, color="r", linestyle="--")
            ax_flow.axvline(x=ts, color="r", linestyle="--")

    fig_flow.tight_layout()
    fig_vol.tight_layout()
    plt.show()
