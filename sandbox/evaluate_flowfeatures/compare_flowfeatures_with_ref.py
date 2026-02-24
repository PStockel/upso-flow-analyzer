import copy
import matplotlib.dates as mdates
from datetime import datetime, timezone
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from flowanalyzer.autocalibration.ops.aggregation import AggregationParams
from flowanalyzer.autocalibration.ops.reference_filtering import segmentwise_timebased_moving_average
from flowanalyzer.data.configs import EmatSensorFilesConfig, LoadReferencesConfig
from flowanalyzer.data.flow.flowdata import load_flowregime_data_from_storage
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import load_csv_data, load_flowestimations, load_reference_data
from sandbox.dataset_evaluation.ops.utils import convert_unit, get_datetime


READ_CSV_OUTPUT = True

UNIT_CHANGE = True
in_units = {"gas": "m3/h", "oil": "m3/h", "water": "m3/h"}
out_units = {"gas": "mscf/d", "oil": "bbl/d", "water": "bbl/d"}

################# parameters for loading data from generated csv files ################

subfolder = "211ea1b993504232b83e9ec9dffbf463"
# subfolder = "c12bd94808af43f89144ffb706054ea7"
# subfolder = "7cb5e3df0c9448098614f4421762866d"

################# parameters for loading data from storage ################

sensor_id = "rofm-n01-0006"
experiment_id = "LCU_Foster_Separator_801"
separator_id = "LCU_Foster_Separator_801"

start_time = "2025-10-01 00:00:00"
stop_time = "2026-01-01 00:00:00"

separation_timestamp = datetime.strptime("2025-11-30 00:00:00", "%Y-%m-%d %H:%M:%S")

################# parameters for loading flow stability ################

    
job_name = "62_job_flowfeature_inference"
metric = 'liquid_coverage' # Can either be 'flow_stability', liquid_coverage', 'roll_min_of_ds', 'roll_max_of_ds', 'roll_mean_of_ds', or 'roll_std_of_ds'
regime = 'slowslug_regime' # Can either be 'slug_regime', 'slowslug_regime' or 'trend'




if __name__ == "__main__":

    output_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    output_base_path = "az://results"
    output_storage = create_data_storage(get_joined_path(output_base_path, 
                                                         [sensor_id, 
                                                          separator_id, 
                                                          job_name, metric, regime]))

    df = load_flowregime_data_from_storage(metric=metric, 
                                           regime=regime, 
                                           output_storage=output_storage)
    
    feature_timestamps = df['timestamps'].to_numpy()
    feature_data = np.stack(df["amplitudes"].to_numpy())

    start_timestamp = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    stop_timestamp = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    feature_data = feature_data[np.bitwise_and(feature_timestamps>=start_timestamp.timestamp(), 
                                               feature_timestamps<=stop_timestamp.timestamp())]
    feature_timestamps = feature_timestamps[np.bitwise_and(feature_timestamps>=start_timestamp.timestamp(), 
                                                           feature_timestamps<=stop_timestamp.timestamp())]



    dt = np.median(np.diff(feature_timestamps))
    if dt < 30:
        downsample_factor = int(30 / dt)  # Downsample to 1-minute intervals
        feature_timestamps = feature_timestamps[::downsample_factor]
        feature_data = feature_data[::downsample_factor]


    if READ_CSV_OUTPUT:
        data_path = get_joined_path("./data/", ["customer_results", subfolder])
        output_storage = create_data_storage(data_path)
        flowdata, reference_data = load_csv_data(output_storage)

    else:
        # input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
        input_base_path = "./data/results"
        reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")


        data_path = get_joined_path(reference_output_base_path, [separator_id])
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

        evaluate_liquid = False
        phase_list = ["gas", "liquid"] if evaluate_liquid else ["water","oil", "gas"]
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



    num_phases = len(flowdata.keys())

    aggregation_params = AggregationParams(
        add_histogram_features=False,
        separator_sampling_time=900,
        aligned_timestamps_between_phases=True,
        combine_to_liquid=("liquid" in list(flowdata.keys())),
        )

    # aggregate flowdata to reference timestamps
    flowdata_aggregated, reference_aggregated = aggregation_params.apply_to_flows(
        data=copy.deepcopy(flowdata),
        reference_flowdata=copy.deepcopy(reference_data),
    )


    if UNIT_CHANGE:
        for phase in flowdata_aggregated.keys():
            for flow in flowdata_aggregated[phase]:
                flow.flowrate = convert_unit(np.array([flow.flowrate]),
                                                 in_units[phase], 
                                                 out_units[phase] )[0]
        for phase in reference_aggregated.keys():
            for ref in reference_aggregated[phase]:
                ref.flowrate = convert_unit(np.array([ref.flowrate]),
                                                 in_units[phase], 
                                                 out_units[phase] )[0]
                
    reference_filtered = {}
    for phase in reference_data.keys():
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



    fig = plt.figure(num=1)

    liquid_flowdata_timestamps = np.squeeze(
            np.array([flow.timestamp for flow in flowdata_aggregated['oil']])
        )
    liquid_flowdata_array = np.squeeze(np.array([flowdata_aggregated['oil'][idx].flowrate 
                             + flowdata_aggregated['water'][idx].flowrate
                             for idx in range(len(flowdata_aggregated['oil']))]))

    liquid_reference_array = np.squeeze(
            np.array([reference_aggregated['oil'][idx].flowrate 
                        + reference_aggregated['water'][idx].flowrate
                        for idx in range(len(reference_aggregated['oil']))])
        )
    liquid_reference_timestamps = np.squeeze(
            np.array([ref.timestamp for ref in reference_aggregated['oil']])
        )
    
    liquid_flowdata_array = liquid_flowdata_array[liquid_flowdata_timestamps>=feature_timestamps[0]]  
    liquid_reference_array = liquid_reference_array[liquid_reference_timestamps>=feature_timestamps[0]]
    liquid_flowdata_timestamps = liquid_flowdata_timestamps[liquid_flowdata_timestamps>=feature_timestamps[0]]
    liquid_reference_timestamps = liquid_reference_timestamps[liquid_reference_timestamps>=feature_timestamps[0]]

    ax_flow = fig.add_subplot(2, 1,1)
    

    ax_flow.xaxis.set_major_formatter(date_format)

    ax_flow.plot(
        get_datetime(liquid_reference_timestamps), 
        np.squeeze(liquid_reference_array), 
        "darkgreen"
    )
    ax_flow.plot(get_datetime(liquid_flowdata_timestamps), np.squeeze(liquid_flowdata_array), "b")
    if UNIT_CHANGE:
        ax_flow.set_ylabel(f"Flowrate [{out_units["oil"]}]")
    else:
        ax_flow.set_ylabel("Flowrate [m³/h]")

    ax_flow.set_title(f"Liquid flowrate")
    ax_flow.set_xlabel("Time")
    ax_flow.legend(["Reference", "Estimation"])

    ax_feature = fig.add_subplot(2, 1,2)
    ax_feature.xaxis.set_major_formatter(date_format)
    ax_feature.plot(get_datetime(feature_timestamps), 100*np.squeeze(feature_data), "orange")
    if metric == 'flow_stability':
        ax_feature.set_ylabel(f"Flow fluctuations [dB/Hz]")
        ax_feature.set_title(f"Flow stability")
    elif metric == 'liquid_coverage':
        ax_feature.set_ylabel(f"Liquid coverage [%]")
        ax_feature.set_title(f"Liquid coverage")
    ax_feature.set_xlabel("Time")



    ax_flow.axvline(x=separation_timestamp, color="r", linestyle="--")
    ax_feature.axvline(x=separation_timestamp, color="r", linestyle="--")


    fig.tight_layout()


    plt.show()