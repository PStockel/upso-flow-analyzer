"""
Script to evaluate flowestimations and separator reference data and save them as csv files 
for further analysis. The script can either read the flowestimations and reference 
data from csv files (if they have been generated in a previous run) or directly from the storage. 
"""

import copy
from logging import Logger
import os
from datetime import datetime, timezone
import polars as pl

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from flowanalyzer.autocalibration.core.aggregation import (
    AggregationParams,
    prepare_reference_data,
)
from flowanalyzer.autocalibration.core.evaluation import plot_error_distribution, plot_train_area
from flowanalyzer.autocalibration.core.reference_filtering import segmentwise_timebased_moving_average
from flowanalyzer.changepoint_detection.change_point_detection import change_point_detection
from sandbox.changepoints import detect_change_points
from flowanalyzer.data.flow.flowdata import FlowData

from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.reference.core.unit import convert_rate_unit

from sandbox.dataset_evaluation.ops.utils import (
    get_datetime,
    save_data_to_csv,
)

DETECT_CHANGE_POINTS = True
UNIT_CHANGE = False

in_units = {"gas": "m3/h", "oil": "m3/h", "water": "m3/h"}
out_units = {"gas": "mscf/d", "oil": "bbl/d", "water": "bbl/d"}



run_id= '933bf28657c047b0862dac7353c66a5d'

start_time = "2026-01-20 00:00:00"
stop_time = "2026-04-26 00:00:00"



############## parameters for well filtering ################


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


# Helper functions for metric calculations
############################################################################


def calculate_flowrate_metrics(estimation: np.ndarray, reference: np.ndarray, 
                               reference_segmented: np.ndarray) -> dict[str, float]:
    """
    Calculate RMS, MAE, and relative MAE for flowrate data.
    
    Args:
        estimation: Estimated flowrates
        reference: Reference flowrates
        reference_segmented: Segmented reference flowrates for relative calculations
        
    Returns:
        Dictionary containing RMS, MAE, and relative MAE
    """
    rms = np.sqrt(np.mean((estimation - reference)**2))
    mae = np.mean(np.abs(estimation - reference))
    rel_mae = np.mean(np.abs(estimation - reference) / (reference_segmented + 1e-6)) * 100
    
    return {"rms": rms, "mae": mae, "rel_mae": rel_mae}


def calculate_volume_metrics(volume_estimation: list[np.ndarray], 
                             volume_reference: list[np.ndarray],
                             volume_baseline: list[np.ndarray] | None = None) -> dict[str, float]:
    """
    Calculate volume-based metrics (RMS, MAE, relative MAE).
    
    Args:
        volume_estimation: List of volume estimation arrays per segment
        volume_reference: List of volume reference arrays per segment  
        volume_baseline: Optional baseline volume arrays for comparison
        
    Returns:
        Dictionary containing volume metrics
    """
    if len(volume_estimation) == 0 or len(volume_reference) == 0:
        return {"rms": np.nan, "mae": np.nan, "rel_mae": np.nan, "rel_mae_baseline": np.nan, 
                "improvement": np.nan}
    
    est_concat = np.concatenate(volume_estimation)
    ref_concat = np.concatenate(volume_reference)
    
    rms = np.sqrt(np.mean((est_concat - ref_concat)**2))
    mae = np.mean(np.abs(est_concat - ref_concat))
    rel_mae = np.mean(np.abs(est_concat - ref_concat) / (ref_concat + 1e-6)) * 100
    
    metrics = {"rms": rms, "mae": mae, "rel_mae": rel_mae}
    
    if volume_baseline is not None and len(volume_baseline) > 0:
        base_concat = np.concatenate(volume_baseline)
        mae_baseline = np.mean(np.abs(base_concat - ref_concat))
        rel_mae_baseline = np.mean(np.abs(base_concat - ref_concat) / (ref_concat + 1e-6)) * 100
        improvement = rel_mae_baseline - rel_mae
        metrics.update({"rel_mae_baseline": rel_mae_baseline, "improvement": improvement})
    
    return metrics


def print_phase_metrics(phase: str, flowrate_train: dict, flowrate_test: dict,
                       flowrate_test_baseline: dict, volume_train: dict, 
                       volume_test: dict, flowrate_train_in_limits: dict | None = None,
                       flowrate_test_in_limits: dict | None = None,
                       volume_train_in_limits: dict | None = None,
                       volume_test_in_limits: dict | None = None):
    """
    Print formatted metrics for a phase.
    
    Args:
        phase: Phase name
        flowrate_train: Training flowrate metrics
        flowrate_test: Test flowrate metrics
        flowrate_test_baseline: Baseline flowrate metrics for test
        volume_train: Training volume metrics
        volume_test: Test volume metrics
        flowrate_train_in_limits: Optional in-limits training flowrate metrics
        flowrate_test_in_limits: Optional in-limits test flowrate metrics
        volume_train_in_limits: Optional in-limits training volume metrics
        volume_test_in_limits: Optional in-limits test volume metrics
    """
    print(f"Phase {phase}:\n")
    print("Flowrates")
    print(f"   Train:     RMS = {flowrate_train['rms']:.2f} m³/h, MAE = {flowrate_train['mae']:.2f} m³/h, "
          f"Rel MAE = {flowrate_train['rel_mae']:.2f} %")
    
    if flowrate_train_in_limits:
        print(f"      in lim: RMS = {flowrate_train_in_limits['rms']:.2f} m³/h, "
              f"MAE = {flowrate_train_in_limits['mae']:.2f} m³/h, "
              f"Rel MAE = {flowrate_train_in_limits['rel_mae']:.2f} %")
    
    print(f"   Test:      RMS = {flowrate_test['rms']:.2f} m³/h, MAE = {flowrate_test['mae']:.2f} m³/h, "
          f"Rel MAE = {flowrate_test['rel_mae']:.2f} %")
    print(f"      Base:   RMS = {flowrate_test_baseline['rms']:.2f} m³/h, "
          f"MAE = {flowrate_test_baseline['mae']:.2f} m³/h, "
          f"Rel MAE = {flowrate_test_baseline['rel_mae']:.2f} %")
    
    improvement = flowrate_test_baseline['rel_mae'] - flowrate_test['rel_mae']
    print(f"              Improvement over baseline: {improvement:.2f} %")
    
    if flowrate_test_in_limits:
        print(f"      in lim: RMS = {flowrate_test_in_limits['rms']:.2f} m³/h, "
              f"MAE = {flowrate_test_in_limits['mae']:.2f} m³/h, "
              f"Rel MAE = {flowrate_test_in_limits['rel_mae']:.2f} %")
        improvement_in_limits = flowrate_test_baseline['rel_mae'] - flowrate_test_in_limits['rel_mae']
        print(f"              Improvement over baseline: {improvement_in_limits:.2f} %")
    
    print("\nVolumes")
    print(f"   Train:     RMS = {volume_train['rms']:.2f} m³, MAE = {volume_train['mae']:.2f} m³, "
          f"Rel MAE = {volume_train['rel_mae']:.2f} %")
    
    if volume_train_in_limits:
        print(f"      in lim: RMS = {volume_train_in_limits['rms']:.2f} m³, "
              f"MAE = {volume_train_in_limits['mae']:.2f} m³, "
              f"Rel MAE = {volume_train_in_limits['rel_mae']:.2f} %")
    
    print(f"   Test:      RMS = {volume_test['rms']:.2f} m³, MAE = {volume_test['mae']:.2f} m³, "
          f"Rel MAE = {volume_test['rel_mae']:.2f} %")
    
    if 'rel_mae_baseline' in volume_test:
        print(f"      Base:   RMS = {volume_test['rms']:.2f} m³, MAE = {volume_test['mae']:.2f} m³, "
              f"Rel MAE = {volume_test['rel_mae_baseline']:.2f} %")
        print(f"              Improvement over baseline: {volume_test['improvement']:.2f} %")
    
    if volume_test_in_limits:
        print(f"      in lim: RMS = {volume_test_in_limits['rms']:.2f} m³, "
              f"MAE = {volume_test_in_limits['mae']:.2f} m³, "
              f"Rel MAE = {volume_test_in_limits['rel_mae']:.2f} %")
        if 'improvement' in volume_test_in_limits:
            print(f"              Improvement over baseline: {volume_test_in_limits['improvement']:.2f} %")
    
    print()




if __name__ == "__main__":

    phase_list = ["water", "oil", "gas"]

    liquid_segment_max = oil_segment_max + water_segment_max
    liquid_segment_min = oil_segment_min + water_segment_min

    segment_min = {"water": water_segment_min, "oil": oil_segment_min, "gas": gas_segment_min, "liquid": liquid_segment_min,"wlr": 0}
    segment_max = {"water": water_segment_max, "oil": oil_segment_max, "gas": gas_segment_max, "liquid": liquid_segment_max, "wlr": 1 }


    #### Read flow estimation and reference from test run using MLflow artifacts
    print(f"Loading test dataset from MLflow run: {run_id}")
    
    # Download and load the test dataset parquet from MLflow
    test_artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{run_id}/test_dataset.parquet"
    )
    run = mlflow.get_run(run_id)
    train_run_id = run.data.params["model_run_url"].split("/")[-1]
    train_artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{train_run_id}/train_dataset.parquet"
    )
    
    # Load training run to get model information
    train_run = mlflow.get_run(train_run_id)
    
    # Extract and display model information
    print(f"\n{'='*80}")
    print("MODEL INFORMATION")
    print(f"{'='*80}")
    print(f"Training Run ID: {train_run_id}")
    
    # Get model class/type
    if "model_class" in train_run.data.params:
        print(f"Model Class: {train_run.data.params['model_class']}")
    
    # Get registered model name if available
    if "registered_model_name" in train_run.data.params:
        print(f"Registered Model: {train_run.data.params['registered_model_name']}")
    
    # Get model name
    if "name" in train_run.data.params:
        print(f"Model Name: {train_run.data.params['name']}")
    
    # Get experiment/sensor information
    if "experiment_id" in train_run.data.params:
        print(f"Experiment ID: {train_run.data.params['experiment_id']}")
    if "sensor_id" in train_run.data.params:
        print(f"Sensor ID: {train_run.data.params['sensor_id']}")
    
    # Get training date
    train_start_time = datetime.fromtimestamp(train_run.info.start_time / 1000, tz=timezone.utc)
    print(f"Training Date: {train_start_time}")
    
    print(f"{'='*80}\n")

    train_df = pl.read_parquet(train_artifact_path)
    test_df = pl.read_parquet(test_artifact_path)
    
    # Automatically detect separation timestamp from data
    train_max_timestamp = train_df.select("timestamps").max().item()
    test_min_timestamp = test_df.select("timestamps").min().item()
    
    # Use the boundary between train and test (midpoint for safety)
    separation_ts = (train_max_timestamp + test_min_timestamp) / 2
    separation_timestamp = datetime.fromtimestamp(separation_ts, tz=timezone.utc).replace(tzinfo=None)
    
    print(f"\nDetected train/test separation at: {separation_timestamp}")
    print(f"  Train data ends at: {datetime.fromtimestamp(train_max_timestamp, tz=timezone.utc)}")
    print(f"  Test data starts at: {datetime.fromtimestamp(test_min_timestamp, tz=timezone.utc)}")

    # Extract phases from column names
    phase_columns = [col for col in test_df.columns if col.endswith('_flow_estimations')]
    phases = [col.replace('_flow_estimations', '') for col in phase_columns]
    
    print(f"Found phases in dataset: {phases}")
    
    # Initialize dictionaries for flowdata and reference_data
    flowdata = {}
    reference_data = {}
    
    # Convert dataframes to FlowData objects for each phase (train + test combined)
    for phase in phases:
        # Process training data
        train_phase_df = train_df.select(
            "timestamps", 
            f"{phase}_flow_estimations", 
            f"{phase}_flow_references"
        ).drop_nulls()
        
        # Process test data
        test_phase_df = test_df.select(
            "timestamps", 
            f"{phase}_flow_estimations", 
            f"{phase}_flow_references"
        ).drop_nulls()
        
        # Combine train and test data, sorted by timestamp
        combined_phase_df = pl.concat([train_phase_df, test_phase_df]).sort("timestamps")
        
        if len(combined_phase_df) > 0:
            # Create FlowData objects for estimations
            flowdata[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=float(row["timestamps"]),
                    flowrate=float(row[f"{phase}_flow_estimations"]),
                )
                for row in combined_phase_df.iter_rows(named=True)
            ]
            
            # Create FlowData objects for references
            reference_data[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=float(row["timestamps"]),
                    flowrate=float(row[f"{phase}_flow_references"]),
                )
                for row in combined_phase_df.iter_rows(named=True)
            ]
    
    print(f"Loaded {len(flowdata)} phases with combined train+test data")
    for phase in flowdata.keys():
        train_count = sum(1 for f in flowdata[phase] if f.timestamp < separation_timestamp.timestamp())
        test_count = len(flowdata[phase]) - train_count
        print(f"  - {phase}: {len(flowdata[phase])} total data points (train: {train_count}, test: {test_count})")

    #####

    
    if DETECT_CHANGE_POINTS:

        change_points_timestamps =detect_change_points(
            timestamps_list=[np.array([ref.timestamp for ref in reference_data[phase]]) 
                             for phase in reference_data.keys()],
            signal_list=[np.array([ref.flowrate for ref in reference_data[phase]]) 
                            for phase in reference_data.keys()],
            timestamp_maxdiff_threshold=6 * 3600,
            timestamp_cluster_threshold=3600,
        ) 
        
        print(f"Detected {len(change_points_timestamps)} change points")
    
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


    # Calculate and print evaluation metrics
    ############################################################################


    # Plot error distribution for each phase
    print("\n" + "="*80)
    print("ERROR METRICS")
    print("="*80)
    print("\n")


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
            

        # Calculate flowrate metrics using helper functions
        flowrate_train_metrics = calculate_flowrate_metrics(
            estimation[train_mask], reference[train_mask], reference_segmented[train_mask]
        )
        flowrate_test_metrics = calculate_flowrate_metrics(
            estimation[test_mask], reference[test_mask], reference_segmented[test_mask]
        )
        flowrate_test_baseline_metrics = calculate_flowrate_metrics(
            baseline_estimation[test_mask], reference[test_mask], reference_segmented[test_mask]
        )
        
        # Calculate in-limits flowrate metrics
        flowrate_train_in_limits_metrics = calculate_flowrate_metrics(
            estimation[train_mask & in_limits], 
            reference[train_mask & in_limits],
            reference_segmented[train_mask & in_limits]
        )
        flowrate_test_in_limits_metrics = calculate_flowrate_metrics(
            estimation[test_mask & in_limits], 
            reference[test_mask & in_limits],
            reference_segmented[test_mask & in_limits]
        )
        
        # Calculate volume metrics using helper functions
        volume_train_metrics = calculate_volume_metrics(
            volume_estimation_train, volume_reference_train
        )
        volume_test_metrics = calculate_volume_metrics(
            volume_estimation_test, volume_reference_test, volume_estimation_base_test
        )
        volume_train_in_limits_metrics = calculate_volume_metrics(
            volume_estimation_train_in_limits, volume_reference_train_in_limits
        )
        volume_test_in_limits_metrics = calculate_volume_metrics(
            volume_estimation_test_in_limits, volume_reference_test_in_limits,
            volume_estimation_base_test_in_limits
        )
        
        # Print metrics using helper function
        print_phase_metrics(
            phase=phase,
            flowrate_train=flowrate_train_metrics,
            flowrate_test=flowrate_test_metrics,
            flowrate_test_baseline=flowrate_test_baseline_metrics,
            volume_train=volume_train_metrics,
            volume_test=volume_test_metrics,
            flowrate_train_in_limits=flowrate_train_in_limits_metrics,
            flowrate_test_in_limits=flowrate_test_in_limits_metrics,
            volume_train_in_limits=volume_train_in_limits_metrics,
            volume_test_in_limits=volume_test_in_limits_metrics
        )   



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