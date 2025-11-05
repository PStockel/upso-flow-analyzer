"""
Script to evaluate dataset with embeddings and separator reference data.
"""

import copy
import os
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_embeddings_to_reference,
    aggregate_flowdata_to_reference,
)
from flowanalyzer.data.configs import (
    LoadEmbeddingsConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.flow.reference import interpolate_reference_data
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_embeddings,
    load_flowestimations,
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import (
    combine_to_liquid,
    detect_well_changes,
    get_datetime,
    save_data_to_csv,
)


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

    flowestimations = load_flowestimations(embedding_storage, embedding_config)

    start_time = embeddings[0].timestamp
    stop_time = embeddings[-1].timestamp

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time,
        stop_time=stop_time,
    )

    return embeddings, reference_data, flowestimations


if __name__ == "__main__":
    # decider if CSV output files for incubation are generated
    GENERATE_CSV_OUTPUT = True

    sensor_id = "rofm-n01-0006"
    separator_id = "LCU_Foster_Separator_801__1"

    reference_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-08-22 00:00:00"
    stop_time = "2025-09-30 12:00:00"

    data_path = get_joined_path(reference_output_base_path, [reference_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        reference_file_pattern="Foster",
    )

    data_path = get_joined_path(input_base_path, [sensor_id, separator_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = LoadEmbeddingsConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=True,
    )

    embeddings, reference_data, flowdata = load_dataset(
        reference_storage, reference_config, embedding_storage, embedding_config
    )

    # train test separation timestamps (red dashed lines in plots)
    separation_timestamps = [
        datetime.strptime("2025-09-22 01:00:00", "%Y-%m-%d %H:%M:%S"),
        # datetime.strptime("2025-07-23 18:00:00", "%Y-%m-%d %H:%M:%S"),
    ]

    # Plot fingerprints and reference data
    embedding_timestamps = [emb.timestamp for emb in embeddings]
    embedding_array = [emb.embedding_data for emb in embeddings]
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
        for ts in separation_timestamps:
            ax1.axvline(x=ts, color="r", linestyle="--")
    plt.tight_layout()

    num_phases = len(flowdata.keys())

    # aggregate embeddings and flowdata to reference timestamps
    embeddings_aggregated, reference_aggregated = aggregate_embeddings_to_reference(
        copy.deepcopy(embeddings),
        copy.deepcopy(reference_data),
        separator_sampling_time=900,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=("liquid" in list(flowdata.keys())),
    )
    flowdata_aggregated, _ = aggregate_flowdata_to_reference(
        copy.deepcopy(flowdata),
        copy.deepcopy(reference_data),
        separator_sampling_time=900,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=("liquid" in list(flowdata.keys())),
    )

    # evaluate data completeness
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

    date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format
    # Plot aggregated flowestimations, fingerprints and reference data
    plt.figure()
    for idx, (phase, phase_embeddings) in enumerate(embeddings_aggregated.items()):
        ax1 = plt.subplot(num_phases, 1, idx + 1)
        ax2 = ax1.twinx()
        phase_embedding_timestamps = np.array([emb.timestamp for emb in phase_embeddings])
        phase_embedding_array = np.array([emb.embedding_data for emb in phase_embeddings])

        phase_reference_array = np.array([ref.flowrate for ref in reference_aggregated[phase]])
        phase_reference_timestamps = np.array(
            [ref.timestamp for ref in reference_aggregated[phase]]
        )

        ax1.plot(
            get_datetime(phase_embedding_timestamps), np.squeeze(phase_embedding_array)[:, 0], "g-"
        )
        ax2.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            "tab:orange",
        )

        ax1.xaxis.set_major_formatter(date_format)
        ax1.set_ylabel("Embedding", color="g")
        ax2.set_ylabel("Reference [m³/h]", color="tab:orange")
        ax1.set_title(f"Phase {phase}")
        ax1.set_xlabel("Time")
        for ts in separation_timestamps:
            ax1.axvline(x=ts, color="r", linestyle="--")

    fig_vol = plt.figure()
    fig_flow = plt.figure()
    for idx, (phase, phase_flowdata) in enumerate(flowdata_aggregated.items()):
        phase_flowdata_timestamps = np.squeeze(
            np.array([flow.timestamp for flow in phase_flowdata])
        )
        phase_flowdata_array = np.squeeze(np.array([flow.flowrate for flow in phase_flowdata]))

        phase_embedding_array = np.squeeze(
            np.array([emb.embedding_data for emb in embeddings_aggregated[phase]])
        )

        phase_reference_array = np.squeeze(
            np.array([ref.flowrate for ref in reference_aggregated[phase]])
        )
        phase_reference_timestamps = np.squeeze(
            np.array([ref.timestamp for ref in reference_aggregated[phase]])
        )

        # calculate well change indexes for aggregated data
        well_change_idxs = detect_well_changes(
            phase_flowdata_timestamps, [phase_embedding_array[:, 0], phase_reference_array]
        )
        well_change_timestamps = phase_flowdata_timestamps[well_change_idxs]
        print(f"Detected well changes at timestamps {well_change_timestamps} for phase {phase}")

        well_change_idxs = np.insert(
            well_change_idxs, len(well_change_idxs), len(phase_flowdata_timestamps) - 1
        )

        ax_vol = fig_vol.add_subplot(num_phases, 1, idx + 1)
        ax_flow = fig_flow.add_subplot(num_phases, 1, idx + 1)
        for start_idx, stop_idx in zip(well_change_idxs[:-1], well_change_idxs[1:]):
            well_reference_flowrates = phase_reference_array[start_idx:stop_idx]
            well_flowrates = phase_flowdata_array[start_idx:stop_idx]
            well_timestamps = phase_flowdata_timestamps[start_idx:stop_idx]

            well_reference_volume = np.cumsum(
                well_reference_flowrates
                * np.diff(well_timestamps, prepend=well_timestamps[0])
                / 3600
            )
            well_volume = np.cumsum(
                well_flowrates * np.diff(well_timestamps, prepend=well_timestamps[0]) / 3600
            )

            ax_flow.plot(
                get_datetime(well_timestamps),
                np.squeeze(well_reference_flowrates),
                "tab:orange",
                label="Reference",
            )
            ax_flow.plot(
                get_datetime(well_timestamps), np.squeeze(well_flowrates), "b", label="Estimation"
            )

            ax_vol.plot(
                get_datetime(well_timestamps),
                np.squeeze(well_reference_volume),
                "tab:orange",
                label="Reference",
            )
            ax_vol.plot(
                get_datetime(well_timestamps), np.squeeze(well_volume), "b", label="Estimation"
            )

        ax_flow.xaxis.set_major_formatter(date_format)
        ax_flow.set_ylabel("Flowrate [m³/h]")
        ax_flow.set_title(f"Phase {phase}")
        ax_flow.set_xlabel("Time")
        ax_flow.legend()

        ax_vol.xaxis.set_major_formatter(date_format)
        ax_vol.set_ylabel("Volume [m³]")
        ax_vol.set_title(f"Phase {phase}")
        ax_vol.set_xlabel("Time")
        ax_vol.legend()

        for ts in separation_timestamps:
            ax_vol.axvline(x=ts, color="r", linestyle="--")
            ax_flow.axvline(x=ts, color="r", linestyle="--")

    fig_flow.tight_layout()
    fig_vol.tight_layout()

    # Plot complete flowestimations and reference data
    if "liquid" in list(flowdata.keys()):
        combine_to_liquid(reference_data)
    else:
        reference_data = interpolate_reference_data(
            reference_flowdata=reference_data,
            separator_sampling_time=900,
        )
    plt.figure()
    for idx, (phase, phase_reference) in enumerate(reference_data.items()):
        flowestimation_timestamps = [data.timestamp for data in flowdata[phase]]
        flowestimation_array = [data.flowrate for data in flowdata[phase]]

        phase_reference_array = [ref.flowrate for ref in phase_reference]
        phase_reference_timestamps = [ref.timestamp for ref in phase_reference]

        ax = plt.subplot(num_phases, 1, idx + 1)
        ax.plot(
            get_datetime(flowestimation_timestamps),
            np.squeeze(flowestimation_array),
            "b",
            label="Flowestimation",
        )
        ax.plot(
            get_datetime(phase_reference_timestamps),
            np.squeeze(phase_reference_array),
            "tab:orange",
            label="Reference",
        )

        date_format = mdates.DateFormatter("%Y-%m-%d %H")
        ax.xaxis.set_major_formatter(date_format)
        ax.set_ylabel("Flowrate [m³/h]")
        ax.set_title(f"Phase {phase}")
        ax.set_xlabel("Time")
        for ts in separation_timestamps:
            ax.axvline(x=ts, color="r", linestyle="--")
        ax.legend()

    plt.tight_layout()
    plt.show()

    # generate CSV output files for incubation
    if GENERATE_CSV_OUTPUT:
        data_path = get_joined_path("./data/", ["customer_results"])
        output_storage = create_data_storage(data_path)

        liquid_postfix = "_liquid" if "liquid" in list(flowdata.keys()) else ""

        well_change_datetime = get_datetime(well_change_timestamps)
        well_change_data = {
            "well_change_datetime": well_change_datetime,
            "well_change_timestamps": well_change_timestamps,
        }
        save_data_to_csv(output_storage, "well_changes.csv", well_change_data)

        full_sensor_data = {
            "timestamps": np.squeeze([emb.timestamp for emb in embeddings]),
            "postprocessed_embedding[0]": [np.squeeze(emb.embedding_data)[0] for emb in embeddings],
        }
        save_data_to_csv(output_storage, f"full_sensor_data{liquid_postfix}.csv", full_sensor_data)

        full_estimation_data = {
            "timestamps": [data.timestamp for data in flowdata["gas"]],
        }
        for phase, phase_flowrates in flowdata.items():
            full_estimation_data[f"flowestimation_{phase}"] = [
                data.flowrate for data in phase_flowrates
            ]

        save_data_to_csv(
            output_storage, f"full_estimation_data{liquid_postfix}.csv", full_estimation_data
        )

        full_reference_data = {
            "timestamps": np.squeeze([ref.timestamp for ref in reference_data["gas"]]),
        }
        for phase, phase_references in reference_data.items():
            full_reference_data[f"reference_{phase}"] = [data.flowrate for data in phase_references]

        save_data_to_csv(
            output_storage, f"full_reference_data{liquid_postfix}.csv", full_reference_data
        )

        aggregated_data = {
            "timestamps": np.squeeze([emb.timestamp for emb in embeddings_aggregated["water"]])
        }
        for phase, phase_embeddings in embeddings_aggregated.items():
            aggregated_data[f"postprocessed_embedding[0]_{phase}"] = [
                np.squeeze(emb.embedding_data)[0] for emb in phase_embeddings
            ]

        for phase, phase_references in reference_aggregated.items():
            aggregated_data[f"reference_{phase}"] = [data.flowrate for data in phase_references]

        for phase, phase_flowrates in flowdata_aggregated.items():
            aggregated_data[f"flowestimation_{phase}"] = [
                data.flowrate[0] for data in phase_flowrates
            ]

        save_data_to_csv(output_storage, f"aggregated_data{liquid_postfix}.csv", aggregated_data)
