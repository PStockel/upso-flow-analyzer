"""
Script to evaluate flowestimations and separator reference data.
"""

import copy
import os
from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flowanalyzer.autocalibration.ops.aggregation import (
    aggregate_flowdata_to_reference,
)
from flowanalyzer.data.configs import (
    EmatSensorFilesConfig,
    LoadReferencesConfig,
)
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.flow.reference import interpolate_reference_data
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import (
    load_flowestimations,
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import (
    combine_to_liquid,
    detect_well_changes,
    get_datetime,
    save_data_to_csv,
)

def load_csv_data(storage: DataStorage) -> dict:


    with storage.get("well_changes.csv") as file:
        df = pd.read_csv(file)
    data = {col: df[col].to_numpy() for col in df.columns}
    well_change_timestamps = data["well_change_timestamps"]


    with storage.get("full_estimation_data.csv") as file:
        df = pd.read_csv(file)
    flow_estimations = {col: df[col].to_numpy() for col in df.columns}
    timestamps = flow_estimations["timestamps"]    
    well_change_idxs = [np.where(abs(timestamps - ts) < 60)[0] for ts in well_change_timestamps]
    well_change_idxs = [idx[0] for idx in well_change_idxs if len(idx) > 0]
    segments_ids = np.zeros_like(timestamps)
    segments_ids[well_change_idxs] = 1
    segments_ids = np.cumsum(segments_ids)
    flow_estimations = {col.split("_")[-1]: [FlowData(phase_name=col.split("_")[-1], 
                                                      segment=segments_ids[i],
                                                      timestamp=ts, 
                                                      flowrate=flow_estimations[col][i]) 
                                                      for i, ts in enumerate(timestamps)]
                        for col in flow_estimations.keys() if col != "timestamps"}
    

    with storage.get("full_reference_data.csv") as file:
        df = pd.read_csv(file)
    flowreference = {col: df[col].to_numpy() for col in df.columns}
    timestamps = flowreference["timestamps"]
    
    well_change_idxs = [np.where(abs(timestamps - ts) < 60)[0] for ts in well_change_timestamps]
    well_change_idxs = [idx[0] for idx in well_change_idxs if len(idx) > 0]
    segments_ids = np.zeros_like(timestamps)
    segments_ids[well_change_idxs] = 1
    segments_ids = np.cumsum(segments_ids)
    flow_reference = {col.split("_")[-1]: [FlowData(phase_name=col.split("_")[-1], 
                                                    segment=segments_ids[i],
                                                    timestamp=ts, 
                                                    flowrate=flowreference[col][i]) 
                                                    for i, ts in enumerate(timestamps)]
                    for col in flowreference.keys() if col != "timestamps"}
    
    return flow_estimations, flow_reference



READ_CSV_OUTPUT = True
GENERATE_CSV_OUTPUT =  False


if __name__ == "__main__":

    # train test separation timestamps (red dashed lines in plots)
    separation_timestamps = [
        datetime.strptime("2025-12-01 00:00:00", "%Y-%m-%d %H:%M:%S"),
    ]

    evaluate_liquid = False
    phase_list = ["gas", "liquid"] if evaluate_liquid else ["water","oil", "gas"]

    subfolder = "3d8364de5b9b404ca64215928a5d19a4"
    data_path = get_joined_path("./data/", ["customer_results", subfolder])
    output_storage = create_data_storage(data_path)

    if READ_CSV_OUTPUT:
        GENERATE_CSV_OUTPUT = False
        flowdata, reference_data = load_csv_data(output_storage)

    else:
        sensor_id = "rofm-n01-0006"
        experiment_id = "LCU_Foster_Separator_801"

        reference_id = "LCU_Foster_Separator_801"

        input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
        reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

        start_time = "2025-10-01 00:00:00"
        stop_time = "2026-01-01 00:00:00"

        data_path = get_joined_path(reference_output_base_path, [reference_id])
        reference_storage = create_data_storage(data_path)
        reference_config = LoadReferencesConfig(
            reference_file_pattern="Foster",
        )

        data_path = get_joined_path(input_base_path, [sensor_id, experiment_id])
        embedding_storage = create_data_storage(data_path)
        embedding_config = EmatSensorFilesConfig(
            start_time=start_time,
            stop_time=stop_time,
            filter_string="mux_config",
            file_extension=".hdf5",
        )

        flowdata = load_flowestimations(data_storage=embedding_storage, 
                                        config=embedding_config,
                                        phase_list = phase_list
                                        )

        start_time = flowdata[next(iter(flowdata.keys()))][0].timestamp
        stop_time = flowdata[next(iter(flowdata.keys()))][-1].timestamp

        reference_data = load_reference_data(
            reference_storage=reference_storage,
            config=reference_config,
            start_time=start_time,
            stop_time=stop_time,
        )



    num_phases = len(flowdata.keys())

    # aggregate flowdata to reference timestamps
    flowdata_aggregated, reference_aggregated = aggregate_flowdata_to_reference(
        estimations=copy.deepcopy(flowdata),
        reference_flowdata=copy.deepcopy(reference_data),
        separator_sampling_time=900,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=("liquid" in list(flowdata.keys())),
    )

    date_format = mdates.DateFormatter("%Y-%m-%d %H")  # %H is hour in 24-hour format


    # bring estimations and reference data to common timebase for all phases
    common_timestamps = []
    for phase, phase_flowdata in flowdata_aggregated.items():
        if len(common_timestamps) == 0:
            common_timestamps = np.squeeze(
                np.array([data.timestamp for data in phase_flowdata])
            )
        else:
            phase_timestamps = np.squeeze(
                np.array([data.timestamp for data in phase_flowdata])
            )
            common_timestamps = np.intersect1d(common_timestamps, phase_timestamps)
    for phase in flowdata_aggregated.keys():
        flowdata_aggregated[phase] = [
            data
            for data in flowdata_aggregated[phase]
            if data.timestamp in common_timestamps
        ]
        reference_aggregated[phase] = [
            data
            for data in reference_aggregated[phase]
            if data.timestamp in common_timestamps
        ]

    # bring estimations and reference data to common timebase for all phases
    common_timestamps = []
    for phase, phase_flowdata in flowdata.items():
        if len(common_timestamps) == 0:
            common_timestamps = np.squeeze(
                np.array([data.timestamp for data in phase_flowdata])
            )
        else:
            phase_timestamps = np.squeeze(
                np.array([data.timestamp for data in phase_flowdata])
            )
            common_timestamps = np.intersect1d(common_timestamps, phase_timestamps)
    for phase in flowdata.keys():
        flowdata[phase] = [
            data
            for data in flowdata[phase]
            if data.timestamp in common_timestamps
        ]

    phase = list(flowdata_aggregated.keys())[0]
    segments_ids = [ref.segment for ref in reference_aggregated[phase]]
    phase_reference_array = np.squeeze(
            np.array([ref.flowrate for ref in reference_aggregated[phase]])
        )
    phase_reference_timestamps = np.squeeze(
        np.array([ref.timestamp for ref in reference_aggregated[phase]])
    )
    if None in segments_ids or -1 in segments_ids:
        well_change_idxs = detect_well_changes(
            phase_reference_timestamps, [ phase_reference_array]
        )
        segments_ids = np.zeros_like(phase_reference_timestamps)
        segments_ids[well_change_idxs] = 1
        segments_ids = np.cumsum(segments_ids)
    else:
        well_change_idxs = np.where(np.diff(segments_ids)>0)[0] 
        well_change_idxs = np.insert( well_change_idxs,0,0)

    well_change_idxs = np.insert(
        well_change_idxs, len(well_change_idxs), len(phase_reference_timestamps) - 1
    )
    well_change_timestamps = [phase_reference_timestamps[idx] for idx in well_change_idxs]




    # generate CSV output files for incubation
    if GENERATE_CSV_OUTPUT:

        well_change_datetime = get_datetime(well_change_timestamps)
        well_change_data = {
            "well_change_datetime": well_change_datetime,
            "well_change_timestamps": well_change_timestamps,
        }
        save_data_to_csv(output_storage, "well_changes.csv", well_change_data)

        full_estimation_data = {
            "timestamps": [data.timestamp for data in flowdata["gas"]],
        }
        for phase, phase_flowrates in flowdata.items():
            full_estimation_data[f"flowestimation_{phase}"] = [
                data.flowrate for data in phase_flowrates
            ]

        save_data_to_csv(
            output_storage, f"full_estimation_data.csv", full_estimation_data
        )

        full_reference_data = {
            "timestamps": np.squeeze([ref.timestamp for ref in reference_aggregated["gas"]]),
        }
        for phase, phase_references in reference_aggregated.items():
            full_reference_data[f"reference_{phase}"] = [data.flowrate for data in phase_references]

        save_data_to_csv(
            output_storage, f"full_reference_data.csv", full_reference_data
        )

        aggregated_data = {
            "timestamps": np.squeeze([emb.timestamp for emb in flowdata_aggregated["gas"]])
        }

        for phase, phase_references in reference_aggregated.items():
            aggregated_data[f"reference_{phase}"] = [data.flowrate for data in phase_references]

        for phase, phase_flowrates in flowdata_aggregated.items():
            aggregated_data[f"flowestimation_{phase}"] = [
                data.flowrate for data in phase_flowrates
            ]

        save_data_to_csv(output_storage, f"aggregated_data.csv", aggregated_data)


    fig_vol = plt.figure()
    fig_flow = plt.figure()
    for idx, (phase, phase_flowdata) in enumerate(flowdata_aggregated.items()):
        phase_flowdata_timestamps = np.squeeze(
            np.array([flow.timestamp for flow in phase_flowdata])
        )
        phase_flowdata_array = np.squeeze(np.array([flow.flowrate for flow in phase_flowdata]))

        phase_reference_array = np.squeeze(
            np.array([ref.flowrate for ref in reference_aggregated[phase]])
        )
        phase_reference_timestamps = np.squeeze(
            np.array([ref.timestamp for ref in reference_aggregated[phase]])
        )

        ax_vol = fig_vol.add_subplot(num_phases, 1, idx + 1)
        ax_flow = fig_flow.add_subplot(num_phases, 1, idx + 1)
        for start_idx, stop_idx in zip(well_change_idxs[:-1], well_change_idxs[1:]-1):
            well_timestamps = phase_reference_timestamps[start_idx:stop_idx]
            well_reference_flowrates = phase_reference_array[start_idx:stop_idx]
            well_flowrates = phase_flowdata_array[start_idx:stop_idx]

            timestamp_diffs = np.diff(well_timestamps,prepend=well_timestamps[0])


            if len(well_timestamps)<8:
                continue

            well_reference_volume = np.cumsum(
                well_reference_flowrates
                * 900
                # * np.diff(well_timestamps, prepend=well_timestamps[0])
                / 3600
            )
            well_volume = np.cumsum(
                well_flowrates * 900 
                # * np.diff(well_timestamps, prepend=well_timestamps[0])
                / 3600
            )

            ax_flow.plot(
                get_datetime(well_timestamps), np.squeeze(well_reference_flowrates), "tab:orange"
            )
            ax_flow.plot(get_datetime(well_timestamps), np.squeeze(well_flowrates), "b")

            ax_vol.plot(
                get_datetime(well_timestamps), np.squeeze(well_reference_volume), "tab:orange"
            )
            ax_vol.plot(get_datetime(well_timestamps), np.squeeze(well_volume), "b")



        ax_flow.xaxis.set_major_formatter(date_format)
        ax_flow.set_ylabel("Flowrate [m³/h]")
        ax_flow.set_title(f"Phase {phase}")
        ax_flow.set_xlabel("Time")
        ax_flow.legend(["Reference", "Estimation"])

        ax_vol.xaxis.set_major_formatter(date_format)
        ax_vol.set_ylabel("Volume [m³]")
        ax_vol.set_title(f"Phase {phase}")
        ax_vol.set_xlabel("Time")
        ax_vol.legend(["Reference", "Estimation"])
        for ts in separation_timestamps:
            ax_vol.axvline(x=ts, color="r", linestyle="--")
            ax_flow.axvline(x=ts, color="r", linestyle="--")

    fig_flow.tight_layout()
    fig_vol.tight_layout()


##############################################################

    phases = list(flowdata_aggregated.keys())
    reference_aggregated_train = {
        phase: [ref for ref in reference_aggregated[phase] 
                if ref.timestamp < separation_timestamps[0].timestamp()]
        for phase in phases
    }
    example_phase = phases[0]
    segment_ids_train = [ref.segment for ref in reference_aggregated_train[example_phase]]
    segment_ids_train_set = set(segment_ids_train)
    segment_ids= [ref.segment for ref in reference_aggregated[example_phase]]
    segment_ids_set = set(segment_ids)
    flow_train = np.array([[flowdata.flowrate 
                               for flowdata in reference_aggregated_train[phase]]
                               for phase in phases])
    segment_flow_mean_train = np.array([np.mean(flow_train[:, np.array(segment_ids_train) == seg_id], axis=1)
                         for seg_id in segment_ids_train_set])
    segment_flow_std_train = np.array([np.std(flow_train[:, np.array(segment_ids_train) == seg_id], axis=1)
                        for seg_id in segment_ids_train_set])
    
    mean_std_flow = np.mean(segment_flow_std_train, axis=0)

    reference_flow = np.array([[flowdata.flowrate 
                               for flowdata in reference_aggregated[phase]]
                               for phase in phases])
    estimated_flow = np.array([[flowdata.flowrate 
                               for flowdata in flowdata_aggregated[phase]]
                               for phase in phases])
    timestamps = np.array([flowdata.timestamp 
                               for flowdata in flowdata_aggregated[example_phase]])

    plt.figure()
    
    for segment_id in segment_ids_set:
        segment_idxs = np.where(np.array(segment_ids) == segment_id)[0]
        segment_reference_array = reference_flow[:, segment_idxs]
        segment_estimated_array = estimated_flow[:, segment_idxs]
        segment_timestamps = timestamps[segment_idxs]

         
        cur_segment_std_flow = np.std(segment_reference_array, axis=1)
        cur_segment_mean_flow = np.mean(segment_reference_array, axis=1)

        

        for phase_idx, phase in enumerate(phases):

            plt.subplot(len(phases), 1, phase_idx + 1)

            if np.any(np.all( abs(cur_segment_mean_flow.reshape(1,-1) - segment_flow_mean_train) 
                            <cur_segment_std_flow.reshape(1,-1) ,axis=1)  
                           & np.all( abs(cur_segment_std_flow.reshape(1,-1) - segment_flow_std_train) 
                            <cur_segment_std_flow.reshape(1,-1) ,axis=1)  
                           & np.all( cur_segment_std_flow.reshape(1,-1)<mean_std_flow, axis=1)
                    ):
                plt.plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array[phase_idx, :]),
                    "g",
                )
            else:
                plt.plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array[phase_idx, :]),
                    "r",
                )
            plt.plot(
                get_datetime(segment_timestamps),
                np.squeeze(segment_estimated_array[phase_idx, :]),
                "b",
            )
            plt.axvline(x=get_datetime(np.array(segment_timestamps))[-1], 
                        color="k", linestyle="--", linewidth=2)

    for phase_idx, phase in enumerate(phases):
        plt.subplot(len(phases), 1, phase_idx + 1)    
        for ts in separation_timestamps:
            plt.axvline(x=ts, color="r", linestyle="--")
        plt.ylabel("Flowrate [m³/h]")
        plt.title(f"Phase {phase}")
        plt.xlabel("Time")
        plt.legend()
    plt.tight_layout()


    # Plot complete flowestimations and reference data
    if "liquid" in list(flowdata.keys()) and "liquid" not in list(reference_data.keys()):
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


    for phase, phase_flowdata in flowdata_aggregated.items():
        
        reference = np.array([reference.flowrate for reference in reference_aggregated[phase]])
        estimation = np.array([estimation.flowrate for estimation in phase_flowdata])
        timestamps = np.array([estimation.timestamp for estimation in phase_flowdata])
        segment_ids = np.array([estimation.segment for estimation in reference_aggregated[phase]])
        
        test_mask = timestamps >= separation_timestamps[0].timestamp()
        train_mask = timestamps < separation_timestamps[0].timestamp()
        rms_train = np.sqrt( np.mean( (estimation[train_mask] - reference[train_mask])**2 ) )
        rms_test = np.sqrt( np.mean( (estimation[test_mask] - reference[test_mask])**2 ) )
        mae_train = np.mean( np.abs(estimation[train_mask] - reference[train_mask]) )
        mae_test = np.mean( np.abs(estimation[test_mask] - reference[test_mask]) )

        reference_segmented = reference
        segment_ids_set = set(segment_ids)
        for segment_id in segment_ids_set:
            segment_mask = segment_ids == segment_id
            segment_reference = reference[segment_mask]
            segment_mean = np.mean(segment_reference)
            reference_segmented[segment_mask] = segment_mean       


        rel_mae_train = np.mean( np.abs(estimation[train_mask] - reference[train_mask]) 
                                / (reference_segmented[train_mask]+1e-6) ) *100
        rel_mae_test = np.mean( np.abs(estimation[test_mask] - reference[test_mask]) 
                               / (reference_segmented[test_mask]+1e-6) ) *100


        print(f"Phase {phase}: \n"
              f"   Train: RMS  = {rms_train:.2f} m³/h, MAE = {mae_train:.2f} m³/h, Rel MAE = {rel_mae_train:.2f} %\n"
              f"   Test:  RMS  = {rms_test:.2f} m³/h, MAE = {mae_test:.2f} m³/h, Rel MAE = {rel_mae_test:.2f} %")      
        
    plt.show()
