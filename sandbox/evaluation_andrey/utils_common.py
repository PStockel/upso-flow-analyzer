"""
Common Utility Functions for Multiphase Flow Analysis

This module provides shared functionality used across all production scripts:
- Data loading (embeddings and flow data)
- Flow data pairing and integration
- Visualization helpers
"""

import h5py
import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import StandardScaler
from flowanalyzer.data.configs import EmatSensorFilesConfig, LoadReferencesConfig
from flowanalyzer.data.file import DataFile
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.data.sensor.embedding import load_embeddings_from_file
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.ops.data import load_embeddings, load_reference_data


# Import configuration
from sandbox.evaluation_andrey.config_params import (
    SEPARATOR_TIME_CORRECTION_GAS,
    SEPARATOR_TIME_CORRECTION_OIL,
    SEPARATOR_TIME_CORRECTION_WATER,
    SEPARATOR_SAMPLING_INTERVAL_MIN,
    SEPARATOR_SAMPLING_INTERVAL_MAX,
)

def load_data_interval(reference_path, reference_id, sensor_data_path, sensor_id,
                experiment_id, start_time, stop_time):


    
    data_path = get_joined_path(reference_path, [reference_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        reference_file_pattern="Foster",
    )

    data_path = get_joined_path(sensor_data_path, [sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = EmatSensorFilesConfig(
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
    )


    embeddings = load_embeddings(embedding_storage, embedding_config)

    start_time = embeddings[0].timestamp
    stop_time = embeddings[-1].timestamp

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time,
        stop_time=stop_time,
    )

    oil_flow = np.array([ref.flowrate for ref in reference_data.get('oil', [])])
    oil_timestamps = np.array([ref.timestamp for ref in reference_data.get('oil', [])])
    water_flow_train = np.array([ref.flowrate for ref in reference_data.get('water', [])])
    water_timestamps = np.array([ref.timestamp for ref in reference_data.get('water', [])])
    gas_flow = np.array([ref.flowrate for ref in reference_data.get('gas', [])])
    gas_timestamps = np.array([ref.timestamp for ref in reference_data.get('gas', [])])


    emb_timestamps = np.array([emb.timestamp for emb in embeddings])
    emb = np.array([emb.embedding_data.flatten() for emb in embeddings])

    # Calculate flowmeter measurement interval
    train_time_diffs = np.diff(emb_timestamps)
    outlier_threshold = np.mean(train_time_diffs) + np.std(train_time_diffs)
    outlier_indices = np.where(train_time_diffs > outlier_threshold)[0]
    cleaned_time_diffs = np.delete(train_time_diffs, outlier_indices)
    flowmeter_interval = (stats.mode(cleaned_time_diffs, keepdims=True).mode[0] 
                        if len(cleaned_time_diffs) > 0 else 1.0)
    
    oil_flow = preprocess_reference_data(
        oil_timestamps, oil_flow, emb_timestamps, flowmeter_interval,
        time_correction=SEPARATOR_TIME_CORRECTION_OIL,
        interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN,
        interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
        time_shift_seconds=0 )
    water_flow = preprocess_reference_data(
        water_timestamps, water_flow_train, emb_timestamps, flowmeter_interval,
        time_correction=SEPARATOR_TIME_CORRECTION_WATER,
        interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN,
        interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
        time_shift_seconds=0)
    gas_flow = preprocess_reference_data(
        gas_timestamps, gas_flow, emb_timestamps, flowmeter_interval,
        time_correction=SEPARATOR_TIME_CORRECTION_GAS,
        interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN,
        interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
        time_shift_seconds=0)


    return emb_timestamps, emb,oil_flow, water_flow, gas_flow


def load_dataset(data_folder, emb_file, ref_file) :


    # Create data storage
    benchmark_storage = create_data_storage(data_folder)



    print("\n" + "="*70)
    print("LOADING EMBEDDINGS")
    print("="*70)

    emb_timestamps, emb= load_embeddings_fa(benchmark_storage, emb_file)


    # Calculate flowmeter measurement interval
    time_diffs = np.diff(emb_timestamps)
    outlier_threshold = np.mean(time_diffs) + np.std(time_diffs)
    outlier_indices = np.where(time_diffs > outlier_threshold)[0]
    cleaned_time_diffs = np.delete(time_diffs, outlier_indices)
    flowmeter_interval = (stats.mode(cleaned_time_diffs, keepdims=True).mode[0] 
                        if len(cleaned_time_diffs) > 0 else 1.0)
    print(f"\nFlowmeter measurement interval: {flowmeter_interval:.2f} s")

    print("\n" + "="*70)
    print("LOADING AND FILTERING FLOW DATA")
    print("="*70)
    print(f"Separator sampling interval filter: {SEPARATOR_SAMPLING_INTERVAL_MIN}s "
        f"- {SEPARATOR_SAMPLING_INTERVAL_MAX}s")

    # Load raw oil and water data first
        # Apply time correction from config
    print("\nLoading raw phase data...")
    oil_timestamps, oil_flow = load_reference_dataset(benchmark_storage, 
                                                                    ref_file, 'oil') 
    water_timestamps, water_flow = load_reference_dataset(benchmark_storage, 
                                                                        ref_file, 'water')
    gas_timestamps, gas_flow = load_reference_dataset(benchmark_storage, 
                                                                    ref_file, 'gas')

    oil_flow = preprocess_reference_data(
        oil_timestamps, oil_flow, emb_timestamps, flowmeter_interval,
        time_correction=SEPARATOR_TIME_CORRECTION_OIL,
        interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN,
        interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
        time_shift_seconds=0,
    )
    water_flow = preprocess_reference_data(
        water_timestamps, water_flow, emb_timestamps, flowmeter_interval,
        time_correction=SEPARATOR_TIME_CORRECTION_WATER,
        interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN,
        interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
        time_shift_seconds=0)
    gas_flow = preprocess_reference_data(
        gas_timestamps, gas_flow, emb_timestamps, flowmeter_interval,
        time_correction=SEPARATOR_TIME_CORRECTION_GAS,
        interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN,
        interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
        time_shift_seconds=0)
    
    

    return emb_timestamps, emb, oil_flow, water_flow, gas_flow

def load_flowdata_from_hdf5_file(
    flowdata_file: DataFile
) -> dict[str, list[FlowData]]:
    """
    Load flowdata from a file.

    Args:
        flowdata_file: Path to the flowdata file.

    Returns:
        list[FlowData]: List of FlowData objects loaded from the file.
    """

    flowdata = dict()

    with flowdata_file.get() as file:
        with h5py.File(file, "r") as hdf5_file:
            data_group_in_hdf5 = hdf5_file["data"]
            for phase, group in data_group_in_hdf5.items():
                timestamps = group["timestamps"][:]
                flowrates = group["flowrates"][:]
                flowdata[phase] = []
                for idx in range(len(timestamps)):
                    flowdata[phase].append(
                        FlowData(
                            phase_name=phase,
                            timestamp=timestamps[idx],
                            flowrate=flowrates[idx],
                            source_file=flowdata_file,
                        )
                    )

    return flowdata

def load_embeddings_fa(storage, filepath):
    """
    Load embeddings using flowanalyzer modules.
    
    Args:
        storage: DataStorage object
        filepath: Path to HDF5 embedding file
        
    Returns:
        timestamps: Array of timestamps (n_embeddings,)
        embedding_data: Array of flattened embeddings (n_embeddings, n_features)
    """
    embedding_file = DataFile(storage = storage, filepath=filepath)
    
    embeddings = load_embeddings_from_file(embedding_file)
    embeddings = sorted(embeddings, key=lambda x: x.timestamp)
    
    timestamps = np.array([emb.timestamp for emb in embeddings])
    # Flatten each embedding to 1D array
    embedding_data = np.array([emb.embedding_data.flatten() for emb in embeddings])
    
    print(f"Loaded {len(embeddings)} embeddings from {filepath}")
    return timestamps, embedding_data


def load_reference_dataset(storage, filepath, phase):
    """
    Load and filter flow data from HDF5 reference file for a specific phase.
    
    Args:
        storage: DataStorage object
        filepath: Path to HDF5 reference file
        phase: Flow phase ('gas', 'oil', or 'water')
        
    Returns:
        flow_list: List of [[start_time, end_time], flow_value] entries
    """
    reference_file = DataFile(storage=storage, filepath=filepath)
    
    reference_data = load_flowdata_from_hdf5_file(
        flowdata_file=reference_file,
    )
    
    # Extract data for the specified phase
    if phase not in reference_data:
        print(f"Warning: Phase '{phase}' not found in {filepath}")
        return []
    
    phase_data = reference_data[phase]
    
    # Extract timestamps and flows with time correction + additional shift
    phase_timestamps = np.array([ref.timestamp for ref in phase_data]) 

    phase_flows = np.array([
        getattr(ref, 'measured_flow', getattr(ref, 'flowrate', 0)) for ref in phase_data
    ])
    
    
    return phase_timestamps, phase_flows

def preprocess_reference_data(phase_timestamps, phase_flows, emb_timestamps, flowmeter_interval,
                              time_correction, interval_min, interval_max, time_shift_seconds=0):
    """
    Preprocess reference flow data by applying time correction, filtering intervals,
    and validating embedding counts.
    Args:
        phase_timestamps: Array of flow measurement timestamps
        phase_flows: Array of flow measurement values
        emb_timestamps: Array of embedding timestamps
        flowmeter_interval: Expected flowmeter measurement interval
        time_correction: Time correction to apply to flow timestamps
        interval_min: Minimum valid sampling interval
        interval_max: Maximum valid sampling interval
        time_shift_seconds: Additional time shift to apply (default=0)
    Returns:
        flow_list: List of [[start_time, end_time], flow_value] entries
    """

    # Extract timestamps and flows with time correction + additional shift
    phase_timestamps = phase_timestamps + time_correction + time_shift_seconds

    # Calculate intervals
    phase_intervals = np.diff(phase_timestamps)
    phase_flows = phase_flows[1:]  # Align with intervals
    phase_timestamps = phase_timestamps[1:]  # End timestamps
    
    # Filter by interval thresholds
    valid_mask = (phase_intervals >= interval_min) & (phase_intervals <= interval_max)
    
    phase_intervals = phase_intervals[valid_mask]
    phase_flows = phase_flows[valid_mask]
    phase_timestamps = phase_timestamps[valid_mask]
    
    # Validate embedding counts
    flow_list = []
    for i in range(len(phase_intervals)):
        start_time = phase_timestamps[i] - phase_intervals[i]
        end_time = phase_timestamps[i]
        
        # Count embeddings in this interval
        mask = (emb_timestamps >= start_time) & (emb_timestamps < end_time)
        n_embeddings = np.sum(mask)
        expected_n = int(np.round(phase_intervals[i] / flowmeter_interval))
        
        # Only keep if embedding count matches expected (within ±1)
        if abs(n_embeddings - expected_n) <= 1:
            flow_list.append([[start_time, end_time], phase_flows[i]])
    
    return flow_list

def pair_oil_water_measurements(oil_flow_list, water_flow_list, tolerance=1.0):
    """
    Pair oil and water flow measurements by matching timestamps.
    Computes liquid (oil + water) and ratio (oil / liquid) flows.
    
    Args:
        oil_flow_list: List of [[start, end], flow_value] for oil
        water_flow_list: List of [[start, end], flow_value] for water
        tolerance: Maximum time difference (seconds) to consider measurements paired
    
    Returns:
        paired_data: Dict with 'liquid' and 'ratio' flow lists
    """
    paired_liquid = []
    paired_ratio = []
    
    # Create dictionaries keyed by end timestamp for fast lookup
    oil_dict = {flow[0][1]: flow for flow in oil_flow_list}
    water_dict = {flow[0][1]: flow for flow in water_flow_list}
    
    # Find matching timestamps
    for oil_time, oil_data in oil_dict.items():
        # Look for matching water measurement
        best_match = None
        min_diff = float('inf')
        
        for water_time, water_data in water_dict.items():
            time_diff = abs(oil_time - water_time)
            if time_diff < min_diff and time_diff <= tolerance:
                min_diff = time_diff
                best_match = (water_time, water_data)
        
        if best_match is not None:
            water_time, water_data = best_match
            oil_flow = oil_data[1]
            water_flow = water_data[1]
            
            # Calculate liquid (oil + water)
            liquid_flow = oil_flow + water_flow
            
            # Calculate ratio (oil / liquid), handle division by zero
            if liquid_flow > 1e-10:
                ratio_flow = oil_flow / liquid_flow
            else:
                ratio_flow = 0.0
            
            # Use oil interval as reference (should be very close to water interval)
            interval = oil_data[0]
            
            paired_liquid.append([interval, liquid_flow])
            paired_ratio.append([interval, ratio_flow])
    
    print(f"  Paired {len(paired_liquid)} measurements from {len(oil_flow_list)} oil and "
          f"{len(water_flow_list)} water")
    
    return {
        'liquid': paired_liquid,
        'ratio': paired_ratio
    }


def integrate_embeddings(flow_data, emb_timestamps, embeddings):
    """
    Integrate embeddings over flow measurement intervals.
    
    For each flow measurement interval, sums all embeddings within that time window.
    This creates a feature vector representing the aggregate sensor behavior during
    the measurement period.
    
    Args:
        flow_data: List of [[start_time, end_time], flow_value]
        emb_timestamps: Array of embedding timestamps
        embeddings: Array of embedding vectors (n_embeddings, n_features)
    
    Returns:
        integrated_features: Array of integrated features (n_measurements, n_features)
    """
    integrated = []
    
    for interval, flow_val in flow_data:
        start, end = interval
        # Find embeddings in this time window
        mask = (emb_timestamps >= start) & (emb_timestamps < end)
        # Sum embeddings in this window
        integrated.append(np.sum(embeddings[mask], axis=0))
    
    return np.array(integrated)


def calculate_statistics(data):
    """
    Calculate common statistics for a dataset.
    
    Args:
        data: Array of values
        
    Returns:
        stats_dict: Dictionary with mean, std, min, max, mode
    """
    from scipy import stats as sp_stats
    
    return {
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'mode': sp_stats.mode(data, keepdims=True).mode[0] if len(data) > 0 else 0
    }


def print_section_header(title, width=70):
    """Print a formatted section header."""
    print("\n" + "=" * width)
    print(title.upper())
    print("=" * width)





# ============================================================================
# STEP 4: Apply PCA for dimensionality reduction
# ============================================================================
def pca_feature_reduction(features, n_components, phase_name=""):
    """
    Apply PCA to reduce feature dimensionality.
    
    PCA provides orthogonal components that maximize variance in the data,
    offering a principled approach to dimensionality reduction.
    
    Args:
        features: Input features (n_samples, n_features)
        n_components: Number of principal components to keep
        phase_name: Name of the phase for logging
    
    Returns:
        reduced_features: PCA-transformed feature matrix (n_samples, n_components)
        pca_model: Dict containing scaler, PCA model, and explained variance
    """
    # Standardize features before PCA (zero mean, unit variance)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply PCA
    pca = PCA(n_components=n_components, random_state=42)
    reduced_features = pca.fit_transform(features_scaled)
    
    # Calculate explained variance
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    # Store model components
    pca_model = {
        'scaler': scaler,
        'pca': pca,
        'explained_variance_ratio': explained_variance_ratio,
        'cumulative_variance': cumulative_variance,
        'n_components': n_components
    }
    
    return reduced_features, pca_model


def apply_pca_transformation(features, pca_model, phase_name=""):
    """
    Apply PCA transformation to new data using training-derived model.
    
    Args:
        features: Input features (n_samples, n_features)
        pca_model: Dict containing scaler and PCA model from training
        phase_name: Name of the phase for logging
    
    Returns:
        transformed_features: Transformed feature matrix (n_samples, n_components)
    """
    scaler = pca_model['scaler']
    pca = pca_model['pca']
    
    # Apply same standardization and PCA transformation as training
    features_scaled = scaler.transform(features)
    transformed_features = pca.transform(features_scaled)
    
    return transformed_features



def plot_histogram_with_stats(ax, data, color, title, dataset_name):
    """Plot histogram with statistical annotations."""
    stats = calculate_statistics(data)
    
    # Plot histogram
    ax.hist(data, bins=50, color=color, alpha=0.7, edgecolor='black')
    
    # Plot vertical lines with labels
    ax.axvline(x=stats['min'], color='purple', linestyle='--', linewidth=2,
               label=f"Min = {stats['min']:.2f} s")
    ax.axvline(x=stats['max'], color='orange', linestyle='--', linewidth=2,
               label=f"Max = {stats['max']:.2f} s")
    ax.axvline(x=stats['mean'], color='darkgreen', linestyle='--', linewidth=2,
               label=f"Mean = {stats['mean']:.2f} s")
    ax.axvline(x=stats['mode'], color='red', linestyle='-', linewidth=2.5,
               label=f"Mode = {stats['mode']:.2f} s")
    
    ax.set_xlabel('Interval (s)', fontweight='bold', fontsize=11)
    ax.set_ylabel('Frequency', fontweight='bold', fontsize=11)
    ax.set_title(f'{title}\n(n={len(data)})', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=9)



def load_reference_timestamps_from_dataset(storage, filepath):
    """Load reference flow data from HDF5 file for all phases."""
    reference_file = DataFile(storage=storage,filepath=filepath)
    reference_data = load_flowdata_from_hdf5_file( flowdata_file=reference_file)
    
    phases = ['gas', 'oil', 'water']
    time_correction = {
        'gas': SEPARATOR_TIME_CORRECTION_GAS,
        'oil': SEPARATOR_TIME_CORRECTION_OIL,
        'water': SEPARATOR_TIME_CORRECTION_WATER
    }
    
    phase_timestamps = {}
    
    for phase in phases:
        if phase not in reference_data:
            print(f"Warning: Phase '{phase}' not found")
            phase_timestamps[phase] = np.array([])
            continue
        
        phase_data = reference_data[phase]
        timestamps = np.array([ref.timestamp for ref in phase_data]) + time_correction[phase]
        phase_timestamps[phase] = timestamps
        
        print(f"Loaded {len(timestamps)} {phase} measurements from {filepath}")
    
    return phase_timestamps


def plot_phase_histogram(ax, data, color, title, with_outliers=True):
    """Plot histogram with statistical annotations for a single phase."""
    if len(data) == 0:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center', fontsize=14)
        ax.set_title(title, fontsize=13, fontweight='bold')
        return
    
    # Filter outliers if requested
    if not with_outliers:
        mask = (data >= SEPARATOR_SAMPLING_INTERVAL_MIN) & (data <= SEPARATOR_SAMPLING_INTERVAL_MAX)
        data_clean = data[mask]
        n_outliers = len(data) - len(data_clean)
        data = data_clean
        
        if len(data) == 0:
            ax.text(0.5, 0.5, 'No data after filtering', ha='center', va='center', fontsize=12)
            ax.set_title(title, fontsize=12, fontweight='bold')
            return
    else:
        n_outliers = 0
    
    stats = calculate_statistics(data)
    
    # Plot histogram
    ax.hist(data, bins=50, color=color, alpha=0.7, edgecolor='black')
    
    # Plot vertical lines
    ax.axvline(x=stats['min'], color='purple', linestyle='--', linewidth=2,
               label=f"Min = {stats['min']:.2f} s")
    ax.axvline(x=stats['max'], color='orange', linestyle='--', linewidth=2,
               label=f"Max = {stats['max']:.2f} s")
    ax.axvline(x=stats['mean'], color='darkgreen', linestyle='--', linewidth=2,
               label=f"Mean = {stats['mean']:.2f} s")
    ax.axvline(x=stats['mode'], color='black', linestyle='-', linewidth=2.5,
               label=f"Mode = {stats['mode']:.2f} s")
    
    ax.set_xlabel('Interval (s)', fontweight='bold', fontsize=11)
    ax.set_ylabel('Frequency', fontweight='bold', fontsize=11)
    
    title_suffix = f"\n(n={len(data)}"
    if not with_outliers:
        title_suffix += f", removed={n_outliers}, std={stats['std']:.2f}s)"
    else:
        title_suffix += f", std={stats['std']:.2f}s)"
    
    ax.set_title(title + title_suffix, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=8)