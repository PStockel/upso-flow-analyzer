"""
Script to evaluate flowestimations and separator reference data and save them as csv files 
for further analysis. The script can either read the flowestimations and reference 
data from csv files (if they have been generated in a previous run) or directly from the storage. 
"""

import copy
from datetime import datetime, timezone
import polars as pl

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import mlflow
import numpy as np

from flowanalyzer.autocalibration.core.evaluation import calculate_evaluation_metrics, plot_error_distribution, plot_train_area
from flowanalyzer.autocalibration.core.evaluation import baseline_estimation as baseline
from flowanalyzer.autocalibration.core.reference_filtering import segmentwise_timebased_moving_average
from flowanalyzer.data.flow.flowdata import FlowData

from flowanalyzer.reference.core.unit import convert_rate_unit

from sandbox.dataset_evaluation.ops.utils import (
    get_datetime,
)

DETECT_CHANGE_POINTS = True
UNIT_CHANGE = False

in_units = {"gas": "m3/h", "oil": "m3/h", "water": "m3/h"}
out_units = {"gas": "mscf/d", "oil": "bbl/d", "water": "bbl/d"}



run_id= '933bf28657c047b0862dac7353c66a5d'


############## parameters for well filtering ################


gas_segment_max = 10000
gas_segment_min = 1000
oil_segment_max = 10
oil_segment_min = 0
water_segment_max = 10
water_segment_min = 0
liquid_segment_max = 10
liquid_segment_min = 0.5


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
    liquid_segment_max = convert_rate_unit(pl.Series([liquid_segment_max]), in_units["water"], 
                                     out_units["water"]).to_numpy()[0]
    liquid_segment_min = convert_rate_unit(pl.Series([liquid_segment_min]), in_units["water"], 
                                     out_units["water"]).to_numpy()[0]
# Helper functions for metric calculations
############################################################################


def calculate_flowrate_metrics(estimation: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """
    Calculate RMS, MAE, and relative MAE for flowrate data.
    
    Args:
        estimation: Estimated flowrates
        reference: Reference flowrates
        
    Returns:
        Dictionary containing RMS, MAE, and relative MAE
    """
    rms = np.sqrt(np.mean((estimation - reference)**2))
    mae = np.mean(np.abs(estimation - reference))
    rel_mae = np.mean(np.abs(estimation - reference) / (reference + 1e-6)) * 100
    
    return {"rms": rms, "mae": mae, "rel_mae": rel_mae}


def load_mlflow_data(run_id: str) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, str], datetime]:
    """
    Load test and train datasets from MLflow and extract model information.
    
    Args:
        run_id: MLflow run ID for the test dataset
        
    Returns:
        Tuple of (test_df, train_df, model_info_dict, separation_timestamp)
    """
    print(f"Loading test dataset from MLflow run: {run_id}")
    
    # Download test dataset
    test_artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{run_id}/test_dataset.parquet"
    )
    
    # Get train run ID and download train dataset
    run = mlflow.get_run(run_id)
    train_run_id = run.data.params["model_run_url"].split("/")[-1]
    print(f"Loading training dataset from MLflow run: {train_run_id}")
    
    train_artifact_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{train_run_id}/train_dataset.parquet"
    )
    
    # Load training run to get model information
    train_run = mlflow.get_run(train_run_id)
    
    # Extract model information
    model_info = {
        "train_run_id": train_run_id,
        "model_class": train_run.data.params.get("model_class", "N/A"),
        "registered_model_name": train_run.data.params.get("registered_model_name", "N/A"),
        "name": train_run.data.params.get("name", "N/A"),
        "experiment_id": train_run.data.params.get("experiment_id", "N/A"),
        "sensor_id": train_run.data.params.get("sensor_id", "N/A"),
        "training_date": datetime.fromtimestamp(train_run.info.start_time / 1000, tz=timezone.utc)
    }
    
    # Load dataframes
    train_df = pl.read_parquet(train_artifact_path)
    test_df = pl.read_parquet(test_artifact_path)
    
    # Auto-detect separation timestamp
    train_max_timestamp = train_df.select("timestamps").max().item()
    test_min_timestamp = test_df.select("timestamps").min().item()
    separation_ts = (train_max_timestamp + test_min_timestamp) / 2
    separation_timestamp = datetime.fromtimestamp(separation_ts, tz=timezone.utc).replace(tzinfo=None)
    
    return test_df, train_df, model_info, separation_timestamp


def print_model_info(model_info: dict[str, str]) -> None:
    """Print formatted model information."""
    print(f"\n{'='*80}")
    print("MODEL INFORMATION")
    print(f"{'='*80}")
    print(f"Training Run ID: {model_info['train_run_id']}")
    print(f"Model Class: {model_info['model_class']}")
    print(f"Registered Model: {model_info['registered_model_name']}")
    print(f"Model Name: {model_info['name']}")
    print(f"Experiment ID: {model_info['experiment_id']}")
    print(f"Sensor ID: {model_info['sensor_id']}")
    print(f"Training Date: {model_info['training_date']}")
    print(f"{'='*80}\n")


def combine_train_test_data(
    train_df: pl.DataFrame, 
    test_df: pl.DataFrame, 
    separation_ts: float
) -> tuple[dict[str, list[FlowData]], dict[str, list[FlowData]], list[str]]:
    """
    Combine train and test DataFrames into FlowData objects.
    
    Args:
        train_df: Training dataset
        test_df: Test dataset
        separation_ts: Timestamp separating train and test data
        
    Returns:
        Tuple of (flowdata_dict, reference_data_dict, phases_list)
    """
    # Extract phases from column names
    phase_columns = [col for col in test_df.columns if col.endswith('_flow_estimations')]
    phases = [col.replace('_flow_estimations', '') for col in phase_columns]
    
    print(f"Found phases in dataset: {phases}")
    
    flowdata = {}
    reference_data = {}
    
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
        
        # Filter train data to avoid overlap
        train_phase_df = train_phase_df.filter(pl.col("timestamps") <= separation_ts)
        
        # Combine and sort
        combined_phase_df = pl.concat([train_phase_df, test_phase_df]).sort("timestamps")
        
        if len(combined_phase_df) > 0:
            # Create FlowData objects
            flowdata[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=float(row["timestamps"]),
                    flowrate=float(row[f"{phase}_flow_estimations"]),
                )
                for row in combined_phase_df.iter_rows(named=True)
            ]
            
            reference_data[phase] = [
                FlowData(
                    phase_name=phase,
                    timestamp=float(row["timestamps"]),
                    flowrate=float(row[f"{phase}_flow_references"]),
                )
                for row in combined_phase_df.iter_rows(named=True)
            ]
    
    return flowdata, reference_data, phases


def detect_and_assign_segments(
    reference_data: dict[str, list[FlowData]], 
    enable_change_point_detection: bool = True
) -> list[float]:
    """
    Detect change points and assign segment IDs to reference data.
    
    Args:
        reference_data: Dictionary of reference FlowData per phase
        enable_change_point_detection: Whether to detect change points
        
    Returns:
        List of change point timestamps
    """
    change_points_timestamps = []
    
    if enable_change_point_detection:
        from sandbox.changepoints import detect_change_points
        change_points_timestamps = detect_change_points(
            timestamps_list=[np.array([ref.timestamp for ref in reference_data[phase]]) 
                             for phase in reference_data.keys()],
            signal_list=[np.array([ref.flowrate for ref in reference_data[phase]]) 
                            for phase in reference_data.keys()],
            timestamp_maxdiff_threshold=6 * 3600,
            timestamp_cluster_threshold=3600,
        ) 
        print(f"Detected {len(change_points_timestamps)} change points")
    
    # Assign segments to each phase
    for phase in reference_data.keys():
        timestamps = np.array([ref.timestamp for ref in reference_data[phase]])
        well_ids = [getattr(ref, 'well_id', None) for ref in reference_data[phase]]
        
        # Detect well changes
        well_change_idxs = []
        for i in range(1, len(well_ids)):
            if well_ids[i] != well_ids[i-1]:
                well_change_idxs.append(i)
        well_change_idxs = np.array(well_change_idxs)
        
        if enable_change_point_detection:
            # Convert change point timestamps to indices
            changepoint_idxs = []
            for cp_timestamp in change_points_timestamps:
                idx = np.argmin(np.abs(timestamps - cp_timestamp))
                changepoint_idxs.append(idx)
            changepoint_idxs = np.array(changepoint_idxs)
            
            # Combine all change points
            well_change_idxs = np.unique(np.concatenate([
                [0],
                well_change_idxs,
                changepoint_idxs,
            ]))
        
        well_change_idxs = np.sort(well_change_idxs)
        
        # Assign segment IDs
        segment_id = 0
        for i, ref in enumerate(reference_data[phase]):
            if i in well_change_idxs and i > 0:
                segment_id += 1
            ref.segment = segment_id
    
    return change_points_timestamps


def convert_flow_units(flowdata_dict: dict[str, list[FlowData]], 
                       in_units: dict[str, str], 
                       out_units: dict[str, str]) -> None:
    """
    Convert flow units in-place for all FlowData objects.
    
    Args:
        flowdata_dict: Dictionary of FlowData lists per phase
        in_units: Input units per phase
        out_units: Output units per phase
    """
    for phase in flowdata_dict.keys():
        for flow in flowdata_dict[phase]:
            flow.flowrate = convert_rate_unit(
                pl.Series([flow.flowrate]),
                in_units[phase], 
                out_units[phase]
            ).to_numpy()[0]


def check_segment_in_limits(segment_mean: np.ndarray, 
                            segment_min: np.ndarray, 
                            segment_max: np.ndarray) -> bool:
    """
    Check if segment is within specified limits.
    
    Args:
        segment_mean: Mean flow values per phase
        segment_min: Minimum thresholds per phase
        segment_max: Maximum thresholds per phase
        
    Returns:
        True if segment is within all limits
    """
    return bool(np.all(segment_mean > segment_min) and np.all(segment_mean < segment_max))


def calculate_cumulative_volume(flow_array: np.ndarray, time_interval: float = 900) -> np.ndarray:
    """
    Calculate cumulative volume from flow rates.
    
    Args:
        flow_array: Flow rate array
        time_interval: Time interval in seconds (default 900s = 15min)
        
    Returns:
        Cumulative volume array
    """
    return np.cumsum(flow_array * time_interval / 3600)


def plot_segment_on_axes(
    axs: list,
    timestamps: np.ndarray,
    reference_array: np.ndarray,
    reference_filtered_array: np.ndarray,
    estimated_array: np.ndarray,
    reference_volume: np.ndarray,
    estimated_volume: np.ndarray,
    phases: list[str],
    in_limits: bool,
    separation_timestamp: datetime
) -> None:
    """
    Plot flow and volume data for a segment on given axes.
    
    Args:
        axs: List of [flow_axes, volume_axes]
        timestamps: Segment timestamps
        reference_array: Reference flow data [phases x time]
        reference_filtered_array: Filtered reference flow data
        estimated_array: Estimated flow data
        reference_volume: Reference cumulative volume
        estimated_volume: Estimated cumulative volume
        phases: List of phase names
        in_limits: Whether segment is within limits
        separation_timestamp: Train/test separation timestamp
    """
    axs_flow, axs_vol = axs
    datetime_timestamps = get_datetime(timestamps)
    
    # Color coding based on limits
    ref_color = "darkgreen" if in_limits else "r"
    ref_filt_color = "lime" if in_limits else "darkred"
    vol_color = "g" if in_limits else "r"
    
    for phase_idx, phase in enumerate(phases):
        # Plot flow rates
        axs_flow[phase_idx].plot(datetime_timestamps, reference_array[phase_idx, :], ref_color)
        axs_flow[phase_idx].plot(datetime_timestamps, reference_filtered_array[phase_idx, :], ref_filt_color)
        axs_flow[phase_idx].plot(datetime_timestamps, estimated_array[phase_idx, :], "b")
        axs_flow[phase_idx].axvline(x=datetime_timestamps[-1], color="k", linestyle="--", linewidth=1)
        
        # Plot volumes
        axs_vol[phase_idx].plot(datetime_timestamps, estimated_volume[phase_idx, :], vol_color)
        axs_vol[phase_idx].plot(datetime_timestamps, reference_volume[phase_idx, :], "b")
        axs_vol[phase_idx].axvline(x=datetime_timestamps[-1], color="k", linestyle="--", linewidth=1)


def setup_plot_axes(phases: list[str], 
                   separation_timestamp: datetime,
                   unit_change: bool = False,
                   out_units: dict[str, str] | None = None) -> tuple:
    """
    Setup figure and axes for flow and volume plots.
    
    Args:
        phases: List of phase names
        separation_timestamp: Train/test separation timestamp
        unit_change: Whether units were converted
        out_units: Output units dict (required if unit_change=True)
        
    Returns:
        Tuple of ((fig_flow, axs_flow), (fig_vol, axs_vol))
    """
    num_phases = len(phases)
    fig_flow, axs_flow = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8))
    fig_vol, axs_vol = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8))
    
    # Ensure axes are iterable
    if num_phases == 1:
        axs_flow = [axs_flow]
        axs_vol = [axs_vol]
    
    for phase_idx, phase in enumerate(phases):
        # Setup flow axes
        axs_flow[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--")
        axs_flow[phase_idx].set_ylabel(
            f"Flowrate [{out_units[phase]}]" if unit_change and out_units else "Flowrate [m³/h]"
        )
        axs_flow[phase_idx].set_title(f"Phase {phase}")
        axs_flow[phase_idx].set_xlabel("Time")
        axs_flow[phase_idx].legend(["Reference", "Filtered Reference", "Estimation"])
        
        # Setup volume axes
        axs_vol[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--")
        axs_vol[phase_idx].set_ylabel(
            f"Volume [{out_units[phase].split('/')[0] if unit_change and out_units else 'm³'}]"
        )
        axs_vol[phase_idx].set_title(f"Phase {phase}")
        axs_vol[phase_idx].set_xlabel("Time")
        axs_vol[phase_idx].legend(["Estimation", "Reference"])
    
    fig_flow.tight_layout()
    fig_vol.tight_layout()
    
    return (fig_flow, axs_flow), (fig_vol, axs_vol)


def collect_segment_volumes(
    segment_ids_set: set[int],
    segment_ids: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    in_limits: np.ndarray,
    estimation: np.ndarray,
    reference: np.ndarray,
    baseline_estimation: np.ndarray,
    baseline_estimation_in_limits: np.ndarray,
    min_segment_duration: float = 6 * 3600
) -> dict[str, list[np.ndarray]]:
    """
    Collect volume arrays for train and test segments.
    
    Args:
        segment_ids_set: Set of unique segment IDs
        segment_ids: Array of segment IDs for each data point
        train_mask: Boolean mask for training data
        test_mask: Boolean mask for test data
        in_limits: Boolean mask for in-limits data
        estimation: Estimated flow rates
        reference: Reference flow rates
        baseline_estimation: Baseline estimated flow rates
        baseline_estimation_in_limits: Baseline for in-limits data
        min_segment_duration: Minimum segment duration in seconds
        
    Returns:
        Dictionary with volume arrays for different categories
    """
    volumes = {
        "train": [], "train_in_limits": [],
        "test": [], "test_in_limits": [],
        "test_baseline": [], "test_baseline_in_limits": []
    }
    
    for segment_id in segment_ids_set:
        segment_mask = segment_ids == segment_id
        
        # Only process segments with sufficient data
        if np.sum(segment_mask) * 900 <= min_segment_duration:
            continue
        
        # Calculate volumes for train or test
        if np.any(train_mask & segment_mask):
            volumes["train"].append(calculate_cumulative_volume(estimation[segment_mask]))
            volumes["train_in_limits"].append(
                calculate_cumulative_volume(estimation[segment_mask & in_limits])
            )
            volumes["train_in_limits"].append(
                calculate_cumulative_volume(reference[segment_mask & in_limits])
            )
        else:
            volumes["test"].append(calculate_cumulative_volume(estimation[segment_mask]))
            volumes["test"].append(calculate_cumulative_volume(reference[segment_mask]))
            volumes["test_baseline"].append(
                calculate_cumulative_volume(baseline_estimation[segment_mask])
            )
            volumes["test_in_limits"].append(
                calculate_cumulative_volume(estimation[segment_mask & in_limits])
            )
            volumes["test_in_limits"].append(
                calculate_cumulative_volume(reference[segment_mask & in_limits])
            )
            volumes["test_baseline_in_limits"].append(
                calculate_cumulative_volume(baseline_estimation_in_limits[segment_mask & in_limits])
            )
    
    return volumes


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
    # Configuration
    segment_min = {
        "water": water_segment_min, 
        "oil": oil_segment_min, 
        "gas": gas_segment_min, 
        "liquid": liquid_segment_min,
        "wlr": 0
    }
    segment_max = {
        "water": water_segment_max, 
        "oil": oil_segment_max, 
        "gas": gas_segment_max, 
        "liquid": liquid_segment_max, 
        "wlr": 1
    }

    # Load MLflow data
    test_df, train_df, model_info, separation_timestamp = load_mlflow_data(run_id)
    print_model_info(model_info)
    
    print(f"\nDetected train/test separation at: {separation_timestamp}")
    print(f"  Train data ends at: {datetime.fromtimestamp(train_df.select('timestamps').max().item(), tz=timezone.utc)}")
    print(f"  Test data starts at: {datetime.fromtimestamp(test_df.select('timestamps').min().item(), tz=timezone.utc)}")
    
    # Combine train and test data
    flowdata, reference_data, phases = combine_train_test_data(
        train_df, test_df, separation_timestamp.timestamp()
    )
    
    print(f"\nLoaded {len(flowdata)} phases with combined train+test data")
    for phase in flowdata.keys():
        train_count = sum(1 for f in flowdata[phase] if f.timestamp < separation_timestamp.timestamp())
        test_count = len(flowdata[phase]) - train_count
        print(f"  - {phase}: {len(flowdata[phase])} total data points (train: {train_count}, test: {test_count})")
    
    # Detect change points and assign segments
    change_points_timestamps = detect_and_assign_segments(reference_data, DETECT_CHANGE_POINTS)
    
    # Prepare data for evaluation
    flowdata_aggregated = copy.deepcopy(flowdata)
    reference_aggregated = copy.deepcopy(reference_data)
    
    # Convert units if needed
    if UNIT_CHANGE:
        convert_flow_units(flowdata_aggregated, in_units, out_units)
        convert_flow_units(reference_aggregated, in_units, out_units)
    
    # Apply reference filtering
    reference_filtered = {
        phase: segmentwise_timebased_moving_average(
            flowdata_list=reference_aggregated[phase],
            filter_window_duration=3 * 3600,  
        )
        for phase in reference_aggregated.keys()
    }
    
    # Prepare arrays for plotting and analysis
    example_phase = phases[0]
    segment_ids = np.array([ref.segment for ref in reference_aggregated[example_phase]])
    segment_ids_set = set(segment_ids)
    
    segment_min_th = np.array([segment_min[phase] for phase in phases])
    segment_max_th = np.array([segment_max[phase] for phase in phases])
    
    reference_flow = np.array([[ref.flowrate for ref in reference_aggregated[phase]] for phase in phases])
    reference_flow_filtered = np.array([[ref.flowrate for ref in reference_filtered[phase]] for phase in phases])
    estimated_flow = np.array([[flow.flowrate for flow in flowdata_aggregated[phase]] for phase in phases])
    timestamps = np.array([flow.timestamp for flow in flowdata_aggregated[example_phase]])
    
    # Setup plots
    num_phases = len(phases)
    (fig_flow, axs_flow), (fig_vol, axs_vol) = setup_plot_axes(
        phases, separation_timestamp, UNIT_CHANGE, out_units if UNIT_CHANGE else None
    )
    
    # Track segments in limits
    in_limits = np.ones(segment_ids.shape, dtype=bool)
    
    # Plot each segment
    for segment_id in segment_ids_set:
        segment_idxs = np.where(segment_ids == segment_id)[0]
        segment_reference = reference_flow[:, segment_idxs]
        segment_reference_filtered = reference_flow_filtered[:, segment_idxs]
        segment_estimated = estimated_flow[:, segment_idxs]
        segment_timestamps = timestamps[segment_idxs]
        
        # Check if segment is within limits
        cur_segment_mean = np.mean(segment_reference, axis=1)
        segment_in_limits = check_segment_in_limits(cur_segment_mean, segment_min_th, segment_max_th)
        in_limits[segment_ids == segment_id] = segment_in_limits
        
        # Calculate volumes
        segment_volume_ref = np.cumsum(segment_reference * 900 / 3600, axis=1)
        segment_volume_est = np.cumsum(segment_estimated * 900 / 3600, axis=1)
        
        # Plot segment
        plot_segment_on_axes(
            [axs_flow, axs_vol],
            segment_timestamps,
            segment_reference,
            segment_reference_filtered,
            segment_estimated,
            segment_volume_ref,
            segment_volume_est,
            phases,
            segment_in_limits,
            separation_timestamp
        )
    
    # Create in-limits-only plots
    fig_rate, axs_rate = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8))
    fig_vol_limits, axs_vol_limits = plt.subplots(nrows=num_phases, ncols=1, figsize=(10, 8))
    
    # Ensure axes are iterable
    if num_phases == 1:
        axs_rate = [axs_rate]
        axs_vol_limits = [axs_vol_limits]
    
    # Plot only in-limits segments
    for segment_id in segment_ids_set:
        segment_idxs = np.where(segment_ids == segment_id)[0]
        segment_reference = reference_flow[:, segment_idxs]
        segment_reference_filtered = reference_flow_filtered[:, segment_idxs]
        segment_estimated = estimated_flow[:, segment_idxs]
        segment_timestamps = timestamps[segment_idxs]
        
        cur_segment_mean = np.mean(segment_reference, axis=1)
        segment_in_limits = check_segment_in_limits(cur_segment_mean, segment_min_th, segment_max_th)
        
        if segment_in_limits:
            segment_volume_ref = np.cumsum(segment_reference * 900 / 3600, axis=1)
            segment_volume_est = np.cumsum(segment_estimated * 900 / 3600, axis=1)
            datetime_timestamps = get_datetime(segment_timestamps)
            
            for phase_idx, phase in enumerate(phases):
                # Plot flowrates
                axs_rate[phase_idx].plot(datetime_timestamps, segment_reference[phase_idx, :], "darkgreen")
                axs_rate[phase_idx].plot(datetime_timestamps, segment_reference_filtered[phase_idx, :], "lime")
                axs_rate[phase_idx].plot(datetime_timestamps, segment_estimated[phase_idx, :], "b")
                
                # Plot volumes
                axs_vol_limits[phase_idx].plot(datetime_timestamps, segment_volume_est[phase_idx, :], "g")
                axs_vol_limits[phase_idx].plot(datetime_timestamps, segment_volume_ref[phase_idx, :], "b")
    
    # Configure in-limits plot axes
    for phase_idx, phase in enumerate(phases):
        # Flowrate axes
        axs_rate[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--")
        axs_rate[phase_idx].set_ylabel(f"Flowrate [{out_units[phase]}]" if UNIT_CHANGE else "Flowrate [m³/h]")
        axs_rate[phase_idx].set_title(f"Phase {phase} (In-Limits Only)")
        axs_rate[phase_idx].set_xlabel("Time")
        axs_rate[phase_idx].legend(["Reference", "Filtered Reference", "Estimation"])
        
        # Volume axes
        axs_vol_limits[phase_idx].axvline(x=separation_timestamp, color="r", linestyle="--", linewidth=2)
        vol_unit = out_units[phase].split('/')[0] if UNIT_CHANGE else "m³"
        axs_vol_limits[phase_idx].set_ylabel(f"Volume [{vol_unit}]")
        axs_vol_limits[phase_idx].set_title(f"Phase {phase} (In-Limits Only)")
        axs_vol_limits[phase_idx].set_xlabel("Time")
        axs_vol_limits[phase_idx].legend(["Estimation", "Reference"])
    
    fig_rate.tight_layout()
    fig_vol_limits.tight_layout()
    
    # Calculate and print evaluation metrics
    print("\n" + "="*80)
    print("ERROR METRICS")
    print("="*80 + "\n")
    
    for phase, phase_flowdata in flowdata.items():
        
        reference = np.array([reference.flowrate for reference in reference_data[phase]])
        estimation = np.array([estimation.flowrate for estimation in phase_flowdata])
        timestamps = np.array([estimation.timestamp for estimation in phase_flowdata])
        segment_ids = np.array([estimation.segment for estimation in reference_data[phase]])
        
        test_mask = timestamps >= separation_timestamp.timestamp()
        train_mask = timestamps < separation_timestamp.timestamp()
        
        # Initialize baseline estimations
        baseline_estimation = np.ones(estimation.shape) * np.mean(reference[train_mask])
        baseline_estimation_in_limits = np.ones(estimation.shape) * np.mean(reference[train_mask & in_limits])
        
        # Create segmented reference (constant per segment)
        reference_segmented = reference.copy()
        segment_ids_set = set(segment_ids)
        for segment_id in segment_ids_set:
            segment_mask = segment_ids == segment_id
            reference_segmented[segment_mask] = np.mean(reference[segment_mask])
        
        # Collect volume arrays for each train/test category
        volume_lists = {
            "train": [], "train_ref": [],
            "train_in_limits": [], "train_ref_in_limits": [],
            "test": [], "test_ref": [], "test_baseline": [],
            "test_in_limits": [], "test_ref_in_limits": [], "test_baseline_in_limits": []
        }
        
        for segment_id in segment_ids_set:
            segment_mask = segment_ids == segment_id
            
            # Only process segments with sufficient duration (>6 hours)
            if np.sum(segment_mask) * 900 <= 6 * 3600:
                continue
            
            if np.any(train_mask & segment_mask):
                # Training segment
                volume_lists["train"].append(calculate_cumulative_volume(estimation[segment_mask]))
                volume_lists["train_ref"].append(calculate_cumulative_volume(reference[segment_mask]))
                volume_lists["train_in_limits"].append(
                    calculate_cumulative_volume(estimation[segment_mask & in_limits])
                )
                volume_lists["train_ref_in_limits"].append(
                    calculate_cumulative_volume(reference[segment_mask & in_limits])
                )
            else:
                # Test segment
                volume_lists["test"].append(calculate_cumulative_volume(estimation[segment_mask]))
                volume_lists["test_ref"].append(calculate_cumulative_volume(reference[segment_mask]))
                volume_lists["test_baseline"].append(
                    calculate_cumulative_volume(baseline_estimation[segment_mask])
                )
                volume_lists["test_in_limits"].append(
                    calculate_cumulative_volume(estimation[segment_mask & in_limits])
                )
                volume_lists["test_ref_in_limits"].append(
                    calculate_cumulative_volume(reference[segment_mask & in_limits])
                )
                volume_lists["test_baseline_in_limits"].append(
                    calculate_cumulative_volume(baseline_estimation_in_limits[segment_mask & in_limits])
                )
        
        # Calculate flowrate metrics
        flowrate_train_metrics = calculate_flowrate_metrics(estimation[train_mask], reference[train_mask])
        flowrate_test_metrics = calculate_flowrate_metrics(estimation[test_mask], reference[test_mask])
        flowrate_test_baseline_metrics = calculate_flowrate_metrics(
            baseline_estimation[test_mask], reference[test_mask]
        )
        flowrate_train_in_limits_metrics = calculate_flowrate_metrics(
            estimation[train_mask & in_limits], reference[train_mask & in_limits]
        )
        flowrate_test_in_limits_metrics = calculate_flowrate_metrics(
            estimation[test_mask & in_limits], reference[test_mask & in_limits]
        )
        
        # Calculate volume metrics
        volume_train_metrics = calculate_volume_metrics(
            volume_lists["train"], volume_lists["train_ref"]
        )
        volume_test_metrics = calculate_volume_metrics(
            volume_lists["test"], volume_lists["test_ref"], volume_lists["test_baseline"]
        )
        volume_train_in_limits_metrics = calculate_volume_metrics(
            volume_lists["train_in_limits"], volume_lists["train_ref_in_limits"]
        )
        volume_test_in_limits_metrics = calculate_volume_metrics(
            volume_lists["test_in_limits"], volume_lists["test_ref_in_limits"],
            volume_lists["test_baseline_in_limits"]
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