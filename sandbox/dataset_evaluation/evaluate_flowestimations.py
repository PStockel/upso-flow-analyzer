"""
Script to evaluate flowestimations and separator reference data and save them as csv files 
for further analysis. The script can either read the flowestimations and reference 
data from csv files (if they have been generated in a previous run) or directly from the storage. 
"""

import copy
from logging import Logger
import os
from datetime import datetime
import polars as pl

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from flowanalyzer.autocalibration.core.aggregation import (
    AggregationParams,
    prepare_reference_data,
)
from flowanalyzer.autocalibration.core.evaluation import plot_error_distribution, plot_train_area
from flowanalyzer.autocalibration.core.reference_filtering import _get_segments, segmentwise_timebased_moving_average
from flowanalyzer.data.configs import (
    EmatSensorFilesConfig,
    LoadReferencesConfig,
)

from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.reference.core.changepoints import detect_change_points
from flowanalyzer.reference.core.unit import convert_rate_unit
from sandbox.dataset_evaluation.ops.data import (
    load_csv_data,
    load_flowestimations,
    load_reference_data,
)
from sandbox.dataset_evaluation.ops.utils import (
    get_datetime,
    save_data_to_csv,
)

READ_CSV_OUTPUT = True
DETECT_CHANGE_POINTS= True
UNIT_CHANGE = False

in_units = {"gas": "m3/h", "oil": "m3/h", "water": "m3/h"}
out_units = {"gas": "mscf/d", "oil": "bbl/d", "water": "bbl/d"}

################# parameters for loading data from generated csv files ################

# wrong separator (everything generated before april)
# subfolder = "57f4b2be98ed496d85d259316aaaa5aa"
# subfolder = "6be4e630623e4935aaf4bd72b010fdd5"

subfolder = '9099f0ed0e3c4688b45cd0618d2f0a66'
# subfolder = '2816729d6dba4c24a5139927af04a239'

################# parameters for loading data from storage ################

sensor_id = "rofm-n01-0006"
field_id = "LCU_Foster"
experiment_id = "LCU_Foster_Separator_801"
separator_id = "LCU_Foster_Separator_801"

start_time = "2026-01-20 00:00:00"
stop_time = "2026-04-26 00:00:00"

input_base_path = os.getenv("OUTPUT_DATA_LOCATION")

############## parameters for well filtering ################

separation_timestamp = datetime.strptime("2026-03-08 08:00:00", "%Y-%m-%d %H:%M:%S")

gas_segment_max = 10000
gas_segment_min = 100
oil_segment_max = 10
oil_segment_min = 0
water_segment_max = 10
water_segment_min = 0



if UNIT_CHANGE:
    gas_segment_max = convert_rate_unit(pl.Series([gas_segment_max]), in_units["gas"], 
                                   out_units["gas"]).to_numpy()[0]
    gas_segment_min = convert_rate_unit(pl.Series([gas_segment_min]), in_units["gas"], 
                                   out_units["gas"]).to_numpy()[0]
    oil_segment_max = convert_rate_unit(pl.Series([oil_segment_max]), in_units["oil"], 
                                   out_units["oil"]).to_numpy()[0]
    oil_segment_min = convert_rate_unit(pl.Series([oil_segment_min]), in_units["oil"], 
                                   out_units["oil"]).to_numpy()[0]
    water_segment_max = convert_rate_unit(pl.Series([water_segment_max]), in_units["water"], 
                                     out_units["water"]).to_numpy()[0]
    water_segment_min = convert_rate_unit(pl.Series([water_segment_min]), in_units["water"], 
                                     out_units["water"]).to_numpy()[0]






if __name__ == "__main__":

    phase_list = ["water", "oil", "gas"]

    liquid_segment_max = oil_segment_max + water_segment_max
    liquid_segment_min = oil_segment_min + water_segment_min

    segment_min = {"water": water_segment_min, "oil": oil_segment_min, "gas": gas_segment_min, "liquid": liquid_segment_min,"wlr": 0}
    segment_max = {"water": water_segment_max, "oil": oil_segment_max, "gas": gas_segment_max, "liquid": liquid_segment_max, "wlr": 1 }



    
    data_path = get_joined_path("./data/", ["customer_results", subfolder])
    output_storage = create_data_storage(data_path)

    if READ_CSV_OUTPUT:
        flowdata, reference_data = load_csv_data(output_storage)

    else:

        reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")


        data_path = get_joined_path(reference_output_base_path, [field_id, "separators", separator_id])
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

        start_time =next(iter(flowdata.values()))[0].timestamp
        stop_time = next(iter(flowdata.values()))[-1].timestamp

        reference_data = load_reference_data(
            reference_storage=reference_storage,
            config=reference_config,
            start_time=start_time,
            stop_time=stop_time,
        )

        if DETECT_CHANGE_POINTS:
            # Detect change points in the flow signal
            change_points_timestamps = detect_change_points(
                    timestamps_list=[np.array([ref.timestamp for ref in reference_data[phase]]) for phase in reference_data.keys()],
                    signal_list=[np.array([ref.flowrate for ref in reference_data[phase]]) for phase in reference_data.keys()],
                )
        
        # Detect segments for each phase based on well_name and change points
        for phase in reference_data.keys():
            timestamps = np.array([ref.timestamp for ref in reference_data[phase]])
            flowrates = np.array([ref.flowrate for ref in reference_data[phase]])
            well_ids = [getattr(ref, 'well_id', None) for ref in reference_data[phase]]
            
            # Detect well changes from well_id attribute
            well_change_idxs = []
            for i in range(1, len(well_ids)):
                if well_ids[i] != well_ids[i-1]:
                    well_change_idxs.append(i)
            well_change_idxs = np.array(well_change_idxs)
            

            if DETECT_CHANGE_POINTS:
                # Convert change point timestamps to indices
                changepoint_idxs = []
                for cp_timestamp in change_points_timestamps:
                    idx = np.argmin(np.abs(timestamps - cp_timestamp))
                    changepoint_idxs.append(idx)
                changepoint_idxs = np.array(changepoint_idxs)
                
                # Combine well changes and detected change points
                well_change_idxs = np.unique(np.concatenate([
                    [0],  # Start
                    well_change_idxs,
                    changepoint_idxs,
                ]))

            well_change_idxs = np.sort(well_change_idxs)
            
            # Assign segment IDs to each reference point
            segment_id = 0
            for i, ref in enumerate(reference_data[phase]):
                if i in well_change_idxs and i > 0:
                    segment_id += 1
                ref.segment = segment_id

            asdf=0


    # prepare data for evaluation
    ###############################################################




    aggregation_params = AggregationParams(
        add_histogram_features=False,
        separator_sampling_time=900,
        aligned_timestamps_between_phases=True,
        )
    
    flowdata = prepare_reference_data(
            reference_flowdata=flowdata,
            align_timestamps=True,
            separator_sampling_time=900,
        )


    # aggregate flowdata to reference timestamps
    flowdata_aggregated, reference_aggregated = aggregation_params.apply_to_flows(
        data=copy.deepcopy(flowdata),
        reference_flowdata=copy.deepcopy(reference_data),
    )


    num_phases = len(flowdata.keys())


    if UNIT_CHANGE:
        for phase in flowdata_aggregated.keys():
            for flow in flowdata_aggregated[phase]:
                flow.flowrate = convert_rate_unit(pl.Series([flow.flowrate]),
                                                 in_units[phase], 
                                                 out_units[phase] ).to_numpy()[0]
        for phase in reference_aggregated.keys():
            for ref in reference_aggregated[phase]:
                ref.flowrate = convert_rate_unit(pl.Series([ref.flowrate]),
                                                 in_units[phase], 
                                                 out_units[phase] ).to_numpy()[0]
                
    reference_filtered = {}
    for phase in reference_aggregated.keys():
        reference_filtered[phase] = segmentwise_timebased_moving_average(
                flowdata_list=reference_aggregated[phase],
                filter_window_duration=3*3600,  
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


    segment_ids= [ref.segment for ref in reference_aggregated[phase]]
    phase_reference_array = np.squeeze(
            np.array([ref.flowrate for ref in reference_aggregated[phase]])
        )
    phase_reference_timestamps = np.squeeze(
        np.array([ref.timestamp for ref in reference_aggregated[phase]])
    )

    
    well_change_idxs = np.where(np.diff(segment_ids)>0)[0] 
    well_change_idxs = np.insert( well_change_idxs,0,0)

    well_change_idxs = np.insert(
        well_change_idxs, len(well_change_idxs), len(phase_reference_timestamps) - 1
    )
    well_change_timestamps = [phase_reference_timestamps[idx] for idx in well_change_idxs]
    
    # generate CSV output files for flowestimations and reference data
    ###############################################################

    if not READ_CSV_OUTPUT:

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

    # plot flowestimations and reference data
    ###############################################################

    fig_vol = plt.figure(num=1)
    fig_flow = plt.figure(num=1)

    phases = list(flowdata_aggregated.keys())
    num_phases = len(phases)
    for idx, phase in enumerate(phases):
        phase_flowdata = flowdata_aggregated[phase]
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

            # timestamp_diffs = np.diff(well_timestamps,prepend=well_timestamps[0])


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
        if UNIT_CHANGE:
            ax_flow.set_ylabel(f"Flowrate [{out_units[phase]}]")
        else:
            ax_flow.set_ylabel("Flowrate [m³/h]")
        ax_flow.set_title(f"Phase {phase}")
        ax_flow.set_xlabel("Time")
        ax_flow.legend(["Reference", "Estimation"])

        ax_vol.xaxis.set_major_formatter(date_format)
        if UNIT_CHANGE:
            ax_vol.set_ylabel(f"Volume [{out_units[phase].split('/')[0]}]")
        else:
            ax_vol.set_ylabel("Volume [m³]")
        ax_vol.set_title(f"Phase {phase}")
        ax_vol.set_xlabel("Time")
        ax_vol.legend(["Reference", "Estimation"])

        ax_vol.axvline(x=separation_timestamp, color="r", linestyle="--")
        ax_flow.axvline(x=separation_timestamp, color="r", linestyle="--")

    fig_flow.tight_layout()
    fig_vol.tight_layout()



# Plot flowestimations per segment
##############################################################

    reference_aggregated_train = {
        phase: [ref for ref in reference_aggregated[phase] 
                if ref.timestamp < separation_timestamp.timestamp()]
        for phase in phases
    }

    segment_min_th = np.array([segment_min[phase] for phase in phases])
    segment_max_th = np.array([segment_max[phase] for phase in phases])
    example_phase = phases[0]

    well_ids_train = [ref.well_id for ref in reference_aggregated_train[example_phase]]
    segment_ids_train = [ref.segment for ref in reference_aggregated_train[example_phase]]
    segment_ids_train_set = set(segment_ids_train)
    segment_ids= [ref.segment for ref in reference_aggregated[example_phase]]
    segment_ids_set = set(segment_ids)
    flow_train = np.array([[flowdata.flowrate 
                               for flowdata in reference_aggregated_train[phase]]
                               for phase in phases])
    segment_flow_mean_train = np.array([np.mean(
        flow_train[:, np.array(segment_ids_train) == seg_id], axis=1)
                         for seg_id in segment_ids_train_set])
    segment_flow_std_train = np.array([np.std(
        flow_train[:, np.array(segment_ids_train) == seg_id], axis=1)
                        for seg_id in segment_ids_train_set])
    
    mean_std_flow = np.mean(segment_flow_std_train, axis=0)

    reference_flow_filtered = np.array([[flowdata.flowrate 
                               for flowdata in reference_filtered[phase]]
                               for phase in phases])
    reference_flow = np.array([[flowdata.flowrate 
                               for flowdata in reference_aggregated[phase]]
                               for phase in phases])
    estimated_flow = np.array([[flowdata.flowrate 
                               for flowdata in flowdata_aggregated[phase]]
                               for phase in phases])
    timestamps = np.array([flowdata.timestamp 
                               for flowdata in flowdata_aggregated[example_phase]])


    fig_flow, axs_flow = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8))
    fig_vol, axs_vol = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8))

    in_limits = np.ones(np.array(segment_ids).shape, dtype=bool)
    
    for segment_id in segment_ids_set:
        segment_idxs = np.where(np.array(segment_ids) == segment_id)[0]
        segment_reference_array = reference_flow[:, segment_idxs]
        segment_estimated_array = estimated_flow[:, segment_idxs]
        segment_reference_array_filtered = reference_flow_filtered[:, segment_idxs]
        segment_timestamps = timestamps[segment_idxs]

         
        cur_segment_std_flow = np.std(segment_reference_array, axis=1)
        cur_segment_mean_flow = np.mean(segment_reference_array, axis=1)

        segment_in_limits =( np.all(cur_segment_mean_flow>segment_min_th) 
                             and np.all(cur_segment_mean_flow<segment_max_th))

        in_limits[np.array(segment_ids) == segment_id] = segment_in_limits

        segment_reference_volume = np.cumsum(
            segment_reference_array
            * 900
            # * np.diff(well_timestamps, prepend=well_timestamps[0])
            / 3600, axis=1
        )
        segment_volume = np.cumsum(
            segment_estimated_array * 900 
            # * np.diff(well_timestamps, prepend=well_timestamps[0])
            / 3600,axis=1
        )

        for phase_idx, phase in enumerate(phases):


            if segment_in_limits:
                axs_flow[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array[phase_idx, :]),
                    "darkgreen",
                )
                axs_flow[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array_filtered[phase_idx, :]),
                    "lime",
                )

                axs_vol[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_volume[phase_idx, :]),
                    "darkgreen",
                )
            else:
                axs_flow[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array[phase_idx, :]),
                    "r",
                )
                axs_flow[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array_filtered[phase_idx, :]),
                    "darkred",
                )
                axs_vol[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_volume[phase_idx, :]),
                    "r",
                )
            axs_flow[phase_idx].plot(
                get_datetime(segment_timestamps),
                np.squeeze(segment_estimated_array[phase_idx, :]),
                "b",
            )
            axs_vol[phase_idx].plot(
                get_datetime(segment_timestamps),
                np.squeeze(segment_reference_volume[phase_idx, :]),
                "b",
            )
            axs_flow[phase_idx].axvline(x=get_datetime(np.array(segment_timestamps))[-1], 
                        color="k", linestyle="--", linewidth=1)
            axs_vol[phase_idx].axvline(x=get_datetime(np.array(segment_timestamps))[-1], 
                        color="k", linestyle="--", linewidth=1)

    for phase_idx, phase in enumerate(phases): 
        axs_flow[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--")
        if UNIT_CHANGE:
            axs_flow[phase_idx].set_ylabel(f"Flowrate [{out_units[phase]}]")
        else:
            axs_flow[phase_idx].set_ylabel("Flowrate [m³/h]")
        axs_flow[phase_idx].set_title(f"Phase {phase}")
        axs_flow[phase_idx].set_xlabel("Time")
        axs_flow[phase_idx].legend(["Reference", 
                   "Filtered Reference", 
                   "Estimation"])
        axs_vol[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--")
        if UNIT_CHANGE:
            axs_vol[phase_idx].set_ylabel(f"Volume [{out_units[phase]}]")
        else:
            axs_vol[phase_idx].set_ylabel("Volume [m³]")
        axs_vol[phase_idx].set_title(f"Phase {phase}")
        axs_vol[phase_idx].set_xlabel("Time")
        axs_vol[phase_idx].legend(["Reference", 
                   "Filtered Reference", 
                   "Estimation"])
    fig_flow.tight_layout()
    fig_vol.tight_layout()



    fig_vol, axs_vol = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8)) 
    fig_rate, axs_rate = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8)) 

    
    for segment_id in segment_ids_set:
        segment_idxs = np.where(np.array(segment_ids) == segment_id)[0]
        segment_reference_array = reference_flow[:, segment_idxs]
        segment_reference_array_filtered = reference_flow_filtered[:, segment_idxs]
        segment_estimated_array = estimated_flow[:, segment_idxs]
        segment_timestamps = timestamps[segment_idxs]

         
        cur_segment_std_flow = np.std(segment_reference_array, axis=1)
        cur_segment_mean_flow = np.mean(segment_reference_array, axis=1)

        segment_in_limits =( np.all(cur_segment_mean_flow>segment_min_th) 
                             and np.all(cur_segment_mean_flow<segment_max_th))

        segment_reference_volume = np.cumsum(
            segment_reference_array
            * 900
            # * np.diff(well_timestamps, prepend=well_timestamps[0])
            / 3600, axis=1
        )
        segment_volume = np.cumsum(
            segment_estimated_array * 900 
            # * np.diff(well_timestamps, prepend=well_timestamps[0])
            / 3600,axis=1
        )

        for phase_idx, phase in enumerate(phases):


            if segment_in_limits:
                axs_rate[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array[phase_idx, :]),
                    "darkgreen",
                )
                axs_rate[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_array_filtered[phase_idx, :]),
                    "lime",
                )                
                axs_rate[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_estimated_array[phase_idx, :]),
                    "b",
                )


                axs_vol[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_volume[phase_idx, :]),
                    "g",
                )
                axs_vol[phase_idx].plot(
                    get_datetime(segment_timestamps),
                    np.squeeze(segment_reference_volume[phase_idx, :]),
                    "b",
                )


    for phase_idx, phase in enumerate(phases):  
        axs_vol[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--", linewidth=2)
        if UNIT_CHANGE:
            axs_vol[phase_idx].set_ylabel(f"Volume [{out_units[phase].split('/')[0]}]")
        else:
            axs_vol[phase_idx].set_ylabel("Volume [m³]")
        axs_vol[phase_idx].set_title(f"Phase {phase}")
        axs_vol[phase_idx].set_xlabel("Time")
        axs_vol[phase_idx].legend(["Reference", 
                                    "Estimation", 
                                    "Filtered Reference"])
        axs_rate[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--")
        if UNIT_CHANGE:
            axs_rate[phase_idx].set_ylabel(f"Flowrate [{out_units[phase]}]")
        else:
            axs_rate[phase_idx].set_ylabel("Flowrate [m³/h]")
        axs_rate[phase_idx].set_title(f"Phase {phase}")
        axs_rate[phase_idx].set_xlabel("Time")
        axs_rate[phase_idx].legend(["Reference", 
                                    "Filtered Reference",
                                    "Estimation", 
                                    ])
    fig_vol.tight_layout()
    fig_rate.tight_layout()


    # Plot complete flowestimations and reference data
    ############################################################################


    plt.figure()
    for idx, (phase, phase_reference) in enumerate(reference_data.items()):
        flowestimation_timestamps = [data.timestamp for data in flowdata[phase]]
        flowestimation_array = [data.flowrate for data in flowdata[phase]]

        phase_reference_array = [ref.flowrate for ref in phase_reference]
        phase_reference_timestamps = [ref.timestamp for ref in phase_reference]

        ax = plt.subplot(len(reference_data), 1, idx + 1)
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
        if UNIT_CHANGE:
            ax.set_ylabel(f"Flowrate [{out_units[phase]}]")
        else:
            ax.set_ylabel("Flowrate [m³/h]")
        ax.set_title(f"Phase {phase}")
        ax.set_xlabel("Time")
        ax.axvline(x=separation_timestamp, color="r", linestyle="--")
        ax.legend()
    plt.tight_layout()


    # Calculate and print evaluation metrics
    ############################################################################


    for phase, phase_flowdata in flowdata_aggregated.items():
        
        reference = np.array([reference.flowrate for reference in reference_aggregated[phase]])
        estimation = np.array([estimation.flowrate for estimation in phase_flowdata])
        timestamps = np.array([estimation.timestamp for estimation in phase_flowdata])
        segment_ids = np.array([estimation.segment for estimation in reference_aggregated[phase]])
        
        test_mask = timestamps >= separation_timestamp.timestamp()
        train_mask = timestamps < separation_timestamp.timestamp()
        rms_train = np.sqrt( np.mean( (estimation[train_mask] - reference[train_mask])**2 ) )
        rms_test = np.sqrt( np.mean( (estimation[test_mask] - reference[test_mask])**2 ) )
        mae_train = np.mean( np.abs(estimation[train_mask] - reference[train_mask]) )
        mae_test = np.mean( np.abs(estimation[test_mask] - reference[test_mask]) )

        reference_segmented = reference
        segment_ids_set = set(segment_ids)
        volume_estimation_train = []
        volume_reference_train = []
        volume_estimation_test = []
        volume_estimation_base_test = []
        volume_reference_test = []
        volume_estimation_test_in_limits = []
        volume_estimation_base_test_in_limits = []
        volume_reference_test_in_limits = []
        volume_estimation_train_in_limits = []
        volume_reference_train_in_limits = []

        baseline_estimation_in_limits = np.ones(estimation.shape)*np.mean(
            reference[train_mask&in_limits])
        baseline_estimation = np.ones(estimation.shape)*np.mean(reference[train_mask])

        mae_base_test = np.mean( np.abs(baseline_estimation[test_mask] - reference[test_mask]) )
        mae_base_test_in_limits = np.mean( np.abs(baseline_estimation_in_limits[test_mask] - reference[test_mask]) )
        rms_base_test = np.sqrt( np.mean( (baseline_estimation[test_mask] - reference[test_mask])**2 ) )
        rms_base_test_in_limits = np.sqrt( np.mean( (baseline_estimation_in_limits[test_mask] - reference[test_mask])**2 ) )  
        
        for segment_id in segment_ids_set:
            segment_mask = segment_ids == segment_id
            segment_reference = reference[segment_mask]
            segment_mean = np.mean(segment_reference)
            reference_segmented[segment_mask] = segment_mean 
            if len(segment_reference)*900>6*3600:
                if np.any(train_mask & segment_mask):
                    volume_estimation_train.append(np.cumsum(
                        estimation[segment_mask] * 900 / 3600))
                    volume_reference_train.append(np.cumsum(
                        reference[segment_mask] * 900 / 3600))

                    volume_estimation_train_in_limits.append(np.cumsum(
                        estimation[segment_mask] * 900 / 3600))
                    volume_reference_train_in_limits.append(np.cumsum(
                        reference[segment_mask] * 900 / 3600))
                else:
                    volume_estimation_test.append(np.cumsum(
                        estimation[segment_mask] * 900 / 3600))
                    volume_estimation_base_test.append(np.cumsum(
                        baseline_estimation[segment_mask] * 900 / 3600))
                    volume_reference_test.append(np.cumsum(
                        reference[segment_mask] * 900 / 3600))

                    volume_estimation_test_in_limits.append(np.cumsum(
                        estimation[segment_mask] * 900 / 3600))
                    volume_estimation_base_test_in_limits.append(np.cumsum(
                        baseline_estimation_in_limits[segment_mask] * 900 / 3600))
                    volume_reference_test_in_limits.append(np.cumsum(
                        reference[segment_mask] * 900 / 3600))


            if np.any(train_mask & segment_mask):
                volume_estimation_train.append(np.cumsum(
                    estimation[segment_mask] * 900 / 3600))
                volume_reference_train.append(np.cumsum(
                    reference[segment_mask] * 900 / 3600))

                volume_estimation_train_in_limits.append(np.cumsum(
                    estimation[segment_mask] * 900 / 3600))
                volume_reference_train_in_limits.append(np.cumsum(
                    reference[segment_mask] * 900 / 3600))
            else:
                volume_estimation_test.append(np.cumsum(
                    estimation[segment_mask] * 900 / 3600))
                volume_estimation_base_test.append(np.cumsum(
                    baseline_estimation[segment_mask] * 900 / 3600))
                volume_reference_test.append(np.cumsum(
                    reference[segment_mask] * 900 / 3600))

                volume_estimation_test_in_limits.append(np.cumsum(
                    estimation[segment_mask] * 900 / 3600))
                volume_estimation_base_test_in_limits.append(np.cumsum(
                    baseline_estimation_in_limits[segment_mask] * 900 / 3600))
                volume_reference_test_in_limits.append(np.cumsum(
                    reference[segment_mask] * 900 / 3600))
            


        vol_rms_train = np.sqrt(np.mean( (np.concatenate(volume_estimation_train) 
                                          - np.concatenate(volume_reference_train))**2 ))
        vol_rms_test = np.sqrt(np.mean( (np.concatenate(volume_estimation_test) 
                                         - np.concatenate(volume_reference_test))**2 ))
        vol_mae_train = np.mean( np.abs(np.concatenate(volume_estimation_train) 
                                        - np.concatenate(volume_reference_train)) )
        vol_mae_test = np.mean( np.abs(np.concatenate(volume_estimation_test) 
                                       - np.concatenate(volume_reference_test)) )
        vol_mae_base_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test) 
                                - np.concatenate(volume_reference_test)) )
        vol_rms_base_test = np.sqrt( np.mean( (np.concatenate(volume_estimation_base_test) 
                                               - np.concatenate(volume_reference_test))**2 ) )
        vol_rel_mae_train = np.mean( np.abs(np.concatenate(volume_estimation_train) 
                                            - np.concatenate(volume_reference_train)) 
                                    / (np.concatenate(volume_reference_train)+1e-6) ) *100
        vol_rel_mae_test = np.mean( np.abs(np.concatenate(volume_estimation_test) 
                                           - np.concatenate(volume_reference_test)) 
                                   / (np.concatenate(volume_reference_test)+1e-6) ) *100
        vol_rel_mae_base_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test) 
                                           - np.concatenate(volume_reference_test))
                                      / (np.concatenate(volume_reference_test)+1e-6) ) *100
        vol_rel_improvement_test = (vol_rel_mae_base_test - vol_rel_mae_test) 
        vol_rms_in_limits_train = np.sqrt(np.mean( (np.concatenate(volume_estimation_train_in_limits) 
                                            - np.concatenate(volume_reference_train_in_limits))**2 ))
        vol_rms_in_limits_test = np.sqrt(np.mean( (np.concatenate(volume_estimation_test_in_limits) 
                                            - np.concatenate(volume_reference_test_in_limits))**2 ))
        vol_mae_in_limits_train = np.mean( np.abs(np.concatenate(volume_estimation_train_in_limits) 
                                                  - np.concatenate(volume_reference_train_in_limits)) )
        vol_mae_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_test_in_limits) 
                                                 - np.concatenate(volume_reference_test_in_limits)) )

        vol_rel_mae_in_limits_train = np.mean( np.abs(np.concatenate(volume_estimation_train_in_limits) 
                                                      - np.concatenate(volume_reference_train_in_limits)) 
                                    / (np.concatenate(volume_reference_train_in_limits)+1e-6) ) *100
        vol_rel_mae_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_test_in_limits) 
                                                     - np.concatenate(volume_reference_test_in_limits)) 
                                   / (np.concatenate(volume_reference_test_in_limits)+1e-6) ) *100
        vol_mae_base_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test_in_limits) 
                                                 - np.concatenate(volume_reference_test_in_limits)) )        
        vol_rel_mae_base_in_limits_test = (vol_mae_base_in_limits_test 
                                           / (np.concatenate(volume_reference_test_in_limits)+1e-6) ) *100
        vol_rel_improvement_test_in_limits = (vol_rel_mae_base_in_limits_test  
                                               - vol_rel_mae_in_limits_test) 

        vol_rms_train = np.sqrt(np.mean( (np.concatenate(volume_estimation_train) 
                                          - np.concatenate(volume_reference_train))**2 ))
        vol_rms_test = np.sqrt(np.mean( (np.concatenate(volume_estimation_test) 
                                         - np.concatenate(volume_reference_test))**2 ))
        vol_mae_train = np.mean( np.abs(np.concatenate(volume_estimation_train) 
                                        - np.concatenate(volume_reference_train)) )
        vol_mae_test = np.mean( np.abs(np.concatenate(volume_estimation_test) 
                                       - np.concatenate(volume_reference_test)) )
        vol_mae_base_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test) 
                                - np.concatenate(volume_reference_test)) )
        vol_rel_mae_train = np.mean( np.abs(np.concatenate(volume_estimation_train) 
                                            - np.concatenate(volume_reference_train)) 
                                    / (np.concatenate(volume_reference_train)+1e-6) ) *100
        vol_rel_mae_test = np.mean( np.abs(np.concatenate(volume_estimation_test) 
                                           - np.concatenate(volume_reference_test)) 
                                   / (np.concatenate(volume_reference_test)+1e-6) ) *100
        vol_rel_mae_base_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test) 
                                           - np.concatenate(volume_reference_test))
                                      / (np.concatenate(volume_reference_test)+1e-6) ) *100
        vol_rel_improvement_test = (vol_rel_mae_base_test - vol_rel_mae_test) 
        vol_rms_in_limits_train = np.sqrt(np.mean( (np.concatenate(volume_estimation_train_in_limits) 
                                            - np.concatenate(volume_reference_train_in_limits))**2 ))
        vol_rms_in_limits_test = np.sqrt(np.mean( (np.concatenate(volume_estimation_test_in_limits) 
                                            - np.concatenate(volume_reference_test_in_limits))**2 ))
        vol_mae_in_limits_train = np.mean( np.abs(np.concatenate(volume_estimation_train_in_limits) 
                                                  - np.concatenate(volume_reference_train_in_limits)) )
        vol_mae_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_test_in_limits) 
                                                 - np.concatenate(volume_reference_test_in_limits)) )

        vol_rel_mae_in_limits_train = np.mean( np.abs(np.concatenate(volume_estimation_train_in_limits) 
                                                      - np.concatenate(volume_reference_train_in_limits)) 
                                    / (np.concatenate(volume_reference_train_in_limits)+1e-6) ) *100
        vol_rel_mae_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_test_in_limits) 
                                                     - np.concatenate(volume_reference_test_in_limits)) 
                                   / (np.concatenate(volume_reference_test_in_limits)+1e-6) ) *100
        vol_mae_base_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test_in_limits) 
                                                 - np.concatenate(volume_reference_test_in_limits)) )        
        vol_rel_mae_base_in_limits_test = np.mean( np.abs(np.concatenate(volume_estimation_base_test_in_limits) 
                                                 - np.concatenate(volume_reference_test_in_limits))
                                           / (np.concatenate(volume_reference_test_in_limits)+1e-6) ) *100
        vol_rel_improvement_test_in_limits = (vol_rel_mae_base_in_limits_test  
                                               - vol_rel_mae_in_limits_test) 

        rel_mae_train = np.mean( np.abs(estimation[train_mask] - reference[train_mask]) 
                                / (reference_segmented[train_mask]+1e-6) ) *100
        rel_mae_test = np.mean( np.abs(estimation[test_mask] - reference[test_mask]) 
                               / (reference_segmented[test_mask]+1e-6) ) *100
        rel_mae_base_test = np.mean( np.abs(baseline_estimation[test_mask] - reference[test_mask])
                                    / (reference_segmented[test_mask]+1e-6) ) *100
        rms_in_limits_train = np.sqrt(np.mean( (estimation[train_mask & in_limits]  
                                       - reference[train_mask & in_limits])**2 ))
        rms_in_limits_test = np.sqrt(np.mean( (estimation[test_mask & in_limits] 
                                       - reference[test_mask & in_limits])**2 ))
        mae_in_limits_train = np.mean( np.abs(estimation[train_mask & in_limits] 
                                              - reference[train_mask & in_limits]) )
        mae_in_limits_test = np.mean( np.abs(estimation[test_mask & in_limits] 
                                             - reference[test_mask & in_limits]) )
        rel_mae_in_limits_train = np.mean( np.abs(estimation[train_mask & in_limits] 
                                                  - reference[train_mask & in_limits]) 
                                        / (reference_segmented[train_mask & in_limits]+1e-6) ) *100
        rel_mae_in_limits_test = np.mean( np.abs(estimation[test_mask & in_limits] 
                                                 - reference[test_mask & in_limits]) 
                                       / (reference_segmented[test_mask & in_limits]+1e-6) ) *100
        mae_base_in_limits_test = np.mean(np.abs(baseline_estimation_in_limits[test_mask & in_limits] 
                                                      - reference[test_mask & in_limits]))
        rel_mae_base_in_limits_test = np.mean(np.abs(baseline_estimation_in_limits[test_mask & in_limits] 
                                                      - reference[test_mask & in_limits])
                                       / (reference_segmented[test_mask & in_limits]+1e-6) ) *100
        rel_improvement_test = (rel_mae_base_test - rel_mae_test)
        rel_improvement_test_in_limits = (rel_mae_base_in_limits_test - rel_mae_in_limits_test) 
        

        print(f"Phase {phase}: \n")
        print("Flowrates \n"      
            f"   Train:     RMS = {rms_train:.2f} m³/h, MAE = {mae_train:.2f} m³/h, Rel MAE = {rel_mae_train:.2f} %\n"
            f"      in lim: RMS = {rms_in_limits_train:.2f} m³/h, MAE = {mae_in_limits_train:.2f} m³/h, Rel MAE= {rel_mae_in_limits_train:.2f} %\n"
            f"   Test:      RMS = {rms_test:.2f} m³/h, MAE = {mae_test:.2f} m³/h, Rel MAE = {rel_mae_test:.2f} %\n"  
            f"      Base:   RMS = {rms_base_test:.2f} m³/h, MAE = {mae_base_test:.2f} m³/h, Rel MAE = {rel_mae_base_test:.2f} %\n"  
            f"              Improvement over baseline: {rel_improvement_test:.2f} %\n"
            f"      in lim: RMS = {rms_in_limits_test:.2f} m³/h, MAE = {mae_in_limits_test:.2f} m³/h, Rel MAE= {rel_mae_in_limits_test:.2f} %\n" 
            f"              Improvement over baseline: {rel_improvement_test_in_limits:.2f} %\n")  
        
        print(f"Volumes \n"
            f"   Train:     RMS = {vol_rms_train:.2f} m³, MAE = {vol_mae_train:.2f} m³, Rel MAE = {vol_rel_mae_train:.2f} %\n"
            f"      in lim: RMS = {vol_rms_in_limits_train:.2f} m³, MAE = {vol_mae_in_limits_train:.2f} m³, Rel MAE= {vol_rel_mae_in_limits_train:.2f} %\n"
            f"   Test:      RMS = {vol_rms_test:.2f} m³, MAE = {vol_mae_test:.2f} m³, Rel MAE = {vol_rel_mae_test:.2f} %\n"   
            f"      Base:   RMS = {vol_rms_base_test:.2f} m³, MAE = {vol_mae_base_test:.2f} m³, Rel MAE = {vol_rel_mae_base_test:.2f} %\n"
            f"              Improvement over baseline: {vol_rel_improvement_test:.2f} %\n"
            f"      in lim: RMS = {vol_rms_in_limits_test:.2f} m³, MAE = {vol_mae_in_limits_test:.2f} m³, Rel MAE= {vol_rel_mae_in_limits_test:.2f} %\n"
            f"              Improvement over baseline: {vol_rel_improvement_test_in_limits:.2f} %\n")   



    # Plot error distribution for each phase
    print("\n" + "="*80)
    print("ERROR DISTRIBUTION ANALYSIS")
    print("="*80)


    timestamps = np.array([estimation.timestamp for estimation in flowdata_aggregated[phase]])
    reference_arrays = {phase: np.array([ref.flowrate for ref in reference_aggregated[phase]]) 
                        for phase in reference_aggregated.keys()}
    estimation_arrays = {phase: np.array([estimation.flowrate for estimation in flowdata_aggregated[phase]]) 
                        for phase in flowdata_aggregated.keys()}
    test_mask = timestamps >= separation_timestamp.timestamp()
    train_mask = timestamps < separation_timestamp.timestamp()


    references_train = {phase: ref[train_mask] for phase,ref in reference_arrays.items()}
    references_test = {phase: ref[test_mask] for phase,ref in reference_arrays.items()}
    estimation_train = {phase: est[train_mask] for phase,est in estimation_arrays.items()}
    estimation_test = {phase: est[test_mask] for phase,est in estimation_arrays.items()}

    # Plot training area coverage
    _ = plot_train_area(reference = references_train,
                    phase1="gas",
                    phase2="liquid",
                    min_density_threshold=0.05,
                    bins=25)
    
    for phase in estimation_test.keys():
        _ = plot_error_distribution(
            test_estimations_dict=estimation_test,
            test_reference_dict=references_test,
            train_reference_dict=references_train,
            error_phase=phase,
            phase1="gas",
            phase2="liquid",
            error_type="relative",
            bins=25
        )
    
    plt.show()