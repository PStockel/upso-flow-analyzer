"""
Time Shift Analysis for Flow and Feature Correlation

This script performs a grid search over time shifts to find the optimal temporal
alignment between flowmeter embeddings and separator flow measurements. It identifies
the time offset that maximizes correlation between feature values and flow readings.

Algorithm:
1. Load flow data and embeddings (train + test combined)
2. Find the best correlating features for each flow type
3. Apply various time shifts to flow data timestamps
4. Calculate correlation coefficients at each shift
5. Plot correlation vs time shift to identify optimal alignment

Output: Time shift plots showing correlation profiles for top features
"""

from datetime import datetime
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from flowanalyzer.data.configs import EmatSensorFilesConfig, LoadReferencesConfig
from sandbox.dataset_evaluation.ops.data import load_embeddings, load_reference_data


SAVE_FIGURES = False  # Set to True to save figures instead of displaying
LOAD_DATASET = False  # Set to True to load composed dataset; False to load data interval
DATA_FOLDER = './data/benchmark_datasets/benchmark_july25'


# Define sensor, separator IDs and interval for which data should be loaded
sensor_id = "rofm-n01-0006"
experiment_id = "LCU_Foster_Separator_801"
reference_id = "LCU_Foster_Separator_801"
sensor_data_path = os.getenv("OUTPUT_DATA_LOCATION")
reference_data_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")
start_time_train = "2025-09-03 00:00:00"
stop_time_train = "2025-09-03 06:00:00"
start_time_test = "2025-09-03 06:00:00"
stop_time_test = "2025-09-03 12:00:00"




# Import flowanalyzer modules
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path

# Import common utilities
from sandbox.evaluation_andrey.utils_common import (
    load_embeddings_fa,
    integrate_embeddings,
    load_reference_dataset,
    preprocess_reference_data,
)

# Import configuration
from sandbox.evaluation_andrey.config_params import (
    SEPARATOR_TIME_CORRECTION_GAS,
    SEPARATOR_TIME_CORRECTION_OIL,
    SEPARATOR_TIME_CORRECTION_WATER,
    SEPARATOR_SAMPLING_INTERVAL_MIN,
    SEPARATOR_SAMPLING_INTERVAL_MAX,
    N_TOP_FEATURES_FOR_TIME_SHIFT,
    TIME_SHIFT_SEARCH_MIN,
    TIME_SHIFT_SEARCH_MAX,
    TIME_SHIFT_SEARCH_STEP,
)


# ============================================================================
# Find top N correlating features
# ============================================================================
def find_top_n_features(flow_values, integrated_features, n_top=10):
    """
    Find the top N features with highest absolute correlation with flow values.
    
    Args:
        flow_values: Array of flow measurements
        integrated_features: Array of integrated feature vectors
        n_top: Number of top features to return
        
    Returns:
        List of (feature_index, correlation_value) tuples, sorted by abs correlation
    """
    n_features = integrated_features.shape[1]
    correlations = []
    
    # Check correlation of each feature with flow
    for i in range(n_features):
        feature_col = integrated_features[:, i]
        # Only consider features with variation
        if np.std(feature_col) > 1e-10:
            corr = np.corrcoef(flow_values, feature_col)[0, 1]
            if not np.isnan(corr):
                correlations.append((i, corr))
    
    # Sort by absolute correlation (descending)
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Return top N
    return correlations[:min(n_top, len(correlations))]


# ============================================================================
# STEP 5: Calculate correlation for specific feature at given time shift
# ============================================================================
def calculate_feature_correlation_at_shift(flow_train_timestamps, flow_train,
                                            flow_test_timestamps, flow_test,
                                          emb_train_timestamps, emb_train,
                                          emb_test_timestamps, emb_test,
                                          flowmeter_interval, 
                                          feature_idx, time_shift_seconds, 
                                          dataset_type='whole'):
    """
    Calculate correlation for a specific feature at a given time shift.
    
    Args:
        dataset_type: 'train', 'test', or 'whole' - specifies which dataset to use
    
    Returns: correlation coefficient, data count
    """
    # Time corrections for each phase
    time_corrections = {
        'gas': SEPARATOR_TIME_CORRECTION_GAS,
        'oil': SEPARATOR_TIME_CORRECTION_OIL,
        'water': SEPARATOR_TIME_CORRECTION_WATER
    }
    
    flow_train = preprocess_reference_data(phase_timestamps=flow_train_timestamps, 
                                           phase_flows=flow_train, 
                                           emb_timestamps=emb_train_timestamps, 
                                           flowmeter_interval=flowmeter_interval, 
                                           time_correction=time_corrections[phase],  
                                           interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN, 
                                           interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
                                           time_shift_seconds=time_shift_seconds)
    flow_test = preprocess_reference_data(phase_timestamps=flow_test_timestamps, 
                                          phase_flows=flow_test, 
                                          emb_timestamps=emb_test_timestamps, 
                                          flowmeter_interval=flowmeter_interval, 
                                          time_correction=time_corrections[phase], 
                                          interval_min=SEPARATOR_SAMPLING_INTERVAL_MIN, 
                                          interval_max=SEPARATOR_SAMPLING_INTERVAL_MAX,
                                          time_shift_seconds=time_shift_seconds)
    
    # Integrate embeddings
    integrated_train = integrate_embeddings(flow_train, emb_train_timestamps, emb_train)
    integrated_test = integrate_embeddings(flow_test, emb_test_timestamps, emb_test)
    
    # Select dataset based on type
    if dataset_type == 'train':
        if len(integrated_train) == 0:
            return None, 0
        integrated_features = integrated_train
        flow_data = flow_train
    elif dataset_type == 'test':
        if len(integrated_test) == 0:
            return None, 0
        integrated_features = integrated_test
        flow_data = flow_test
    else:  # 'whole'
        if len(integrated_train) == 0 or len(integrated_test) == 0:
            return None, 0
        integrated_features = np.vstack([integrated_train, integrated_test])
        flow_data = flow_train + flow_test
    
    flow_values = np.array([f[1] for f in flow_data])
    
    if len(flow_values) == 0:
        return None, 0
    
    # Calculate correlation for the specific feature
    feature_col = integrated_features[:, feature_idx]
    if np.std(feature_col) > 1e-10:
        corr = np.corrcoef(flow_values, feature_col)[0, 1]
        if not np.isnan(corr):
            return corr, len(flow_values)
    
    return None, 0


# ============================================================================
# MAIN PROCESSING
# ============================================================================

print("\n" + "="*70)
print("TIME SHIFT CORRELATION ANALYSIS")
print("="*70)

# Create data storage
benchmark_storage = create_data_storage(DATA_FOLDER)

# Load embeddings for both train and test
emb_train_file = 'train_embeddings.hdf5'
emb_test_file = 'test_embeddings.hdf5'
# Reference files
ref_train_file = 'train_reference_data.hdf5'
ref_test_file = 'test_reference_data.hdf5'

phases = ['gas', 'oil', 'water']
colors = {'gas': 'red', 'oil': 'green', 'water': 'blue'}


if LOAD_DATASET:
    print("\nLoading embeddings...")
    emb_train_timestamps, emb_train = load_embeddings_fa(benchmark_storage, emb_train_file)
    emb_test_timestamps, emb_test = load_embeddings_fa(benchmark_storage, emb_test_file)
    print(f"Loaded {len(emb_train_timestamps)} train embeddings, {len(emb_test_timestamps)} "
        f"test embeddings")

    flow_train_base = {}
    flow_test_base = {}
    flow_train_timestamps_base = {}
    flow_test_timestamps_base = {}
    for phase in phases:
        print(f"\nLoading reference data for phase: {phase}...")
        # Load flow data without correction 
        flow_train_timestamps_base[phase], flow_train_base[phase] = load_reference_dataset(
            benchmark_storage, ref_train_file, phase, 
        )
        flow_test_timestamps_base[phase], flow_test_base[phase] = load_reference_dataset(
            benchmark_storage, ref_test_file, phase, 
        )
else:

    data_path = get_joined_path(sensor_data_path, [sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)
    embedding_config = EmatSensorFilesConfig(
        start_time=start_time_train,
        stop_time=stop_time_train,
        filter_string="mux_config",
        file_extension=".hdf5",
    )
    embeddings = load_embeddings(embedding_storage, embedding_config)
    emb_train_timestamps = np.array([emb.timestamp for emb in embeddings])
    emb_train = np.array([emb.embedding_data.reshape(-1) for emb in embeddings])

    embedding_config = EmatSensorFilesConfig(
        start_time=start_time_test,
        stop_time=stop_time_test,
        filter_string="mux_config",
        file_extension=".hdf5",
    )
    embeddings = load_embeddings(embedding_storage, embedding_config)
    emb_test_timestamps = np.array([emb.timestamp for emb in embeddings])
    emb_test = np.array([emb.embedding_data.reshape(-1) for emb in embeddings])

   
    data_path = get_joined_path(reference_data_path , [reference_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        reference_file_pattern="Foster",
    )

    start_time_train = int(datetime.strptime(start_time_train, "%Y-%m-%d %H:%M:%S").timestamp())
    stop_time_train  = int(datetime.strptime(stop_time_train, "%Y-%m-%d %H:%M:%S").timestamp())
    start_time_test  = int(datetime.strptime(start_time_test, "%Y-%m-%d %H:%M:%S").timestamp())
    stop_time_test   = int(datetime.strptime(stop_time_test, "%Y-%m-%d %H:%M:%S").timestamp())

    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time_train,
        stop_time=stop_time_train,
    )
    flow_train_timestamps_base = {phase: np.array([ref.timestamp for ref in phase_data]) 
                        for phase,phase_data in reference_data.items()}
    flow_train_base = {phase: np.array([ref.flowrate for ref in phase_data])
                        for phase,phase_data in reference_data.items()}
    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time_test,
        stop_time=stop_time_test,
    )
    flow_test_timestamps_base = {phase: np.array([ref.timestamp for ref in phase_data]) 
                                       for phase,phase_data in reference_data.items()} 
    flow_test_base = {phase: np.array([ref.flowrate for ref in phase_data])
                                        for phase,phase_data in reference_data.items()}


# Calculate flowmeter measurement interval
train_time_diffs = np.diff(emb_train_timestamps)
outlier_threshold = np.mean(train_time_diffs) + np.std(train_time_diffs)
outlier_indices = np.where(train_time_diffs > outlier_threshold)[0]
cleaned_time_diffs = np.delete(train_time_diffs, outlier_indices)
flowmeter_interval = (stats.mode(cleaned_time_diffs, keepdims=True).mode[0] 
                      if len(cleaned_time_diffs) > 0 else 1.0)
print(f"Flowmeter measurement interval: {flowmeter_interval:.2f} s")


# Define time shift range from config
time_shifts = np.arange(TIME_SHIFT_SEARCH_MIN, TIME_SHIFT_SEARCH_MAX + 1, TIME_SHIFT_SEARCH_STEP)
print(f"\nTime shift search range: {TIME_SHIFT_SEARCH_MIN}s to {TIME_SHIFT_SEARCH_MAX}s, "
      f"step {TIME_SHIFT_SEARCH_STEP}s")
print(f"Number of top features to analyze: {N_TOP_FEATURES_FOR_TIME_SHIFT}")


# ============================================================================
# STEP 1: Find top N features at zero shift (baseline)
# ============================================================================
print("\n" + "="*70)
print("FINDING TOP N FEATURES AT BASELINE (ZERO ADDITIONAL SHIFT)")
print("="*70)

baseline_top_features = {}

for phase in phases:
    print(f"\nProcessing {phase.upper()}...")
    
    # Time corrections for each phase
    time_corrections = {
        'gas': SEPARATOR_TIME_CORRECTION_GAS,
        'oil': SEPARATOR_TIME_CORRECTION_OIL,
        'water': SEPARATOR_TIME_CORRECTION_WATER
    }
    



    flow_train = preprocess_reference_data(flow_train_timestamps_base[phase], 
                                           flow_train_base[phase], 
                                           emb_train_timestamps, 
                                           flowmeter_interval, 
                                           time_corrections[phase], 
                                           SEPARATOR_SAMPLING_INTERVAL_MIN, 
                                           SEPARATOR_SAMPLING_INTERVAL_MAX,
                                           0)

    flow_test = preprocess_reference_data(flow_test_timestamps_base[phase], 
                                          flow_test_base[phase], 
                                          emb_test_timestamps, 
                                          flowmeter_interval, 
                                          time_corrections[phase], 
                                          SEPARATOR_SAMPLING_INTERVAL_MIN, 
                                          SEPARATOR_SAMPLING_INTERVAL_MAX,
                                          0)
    # Integrate embeddings
    integrated_train = integrate_embeddings(flow_train, emb_train_timestamps, emb_train)
    integrated_test = integrate_embeddings(flow_test, emb_test_timestamps, emb_test)
    
    if len(integrated_train) == 0 or len(integrated_test) == 0:
        print(f"  No valid data for {phase}")
        baseline_top_features[phase] = []
        continue
    
    # Combine
    integrated_combined = np.vstack([integrated_train, integrated_test])
    flow_combined = flow_train + flow_test
    flow_values_combined = np.array([f[1] for f in flow_combined])
    
    # Find top N features
    top_features = find_top_n_features(flow_values_combined, 
                                       integrated_combined, 
                                       N_TOP_FEATURES_FOR_TIME_SHIFT)
    baseline_top_features[phase] = top_features
    
    print(f"  Top {len(top_features)} features found:")
    for rank, (feat_idx, corr) in enumerate(top_features[:5], 1):  # Show top 5
        print(f"    Rank {rank}: Feature #{feat_idx}, Correlation: {corr:+.6f}")
    if len(top_features) > 5:
        print(f"    ... and {len(top_features) - 5} more")

# ============================================================================
# STEP 2: Search optimal time shift for each top feature - TRAIN/TEST/WHOLE
# ============================================================================
print("\n" + "="*70)
print("SEARCHING OPTIMAL TIME SHIFTS FOR TOP FEATURES")
print("="*70)

# Store results: results[phase][dataset_type][feature_idx] = 
#                                                   {'shifts': [], 'correlations': [], 'counts': []}
dataset_types = ['train', 'test', 'whole']
results = {phase: {ds_type: {} for ds_type in dataset_types} for phase in phases}

for phase in phases:
    if len(baseline_top_features[phase]) == 0:
        print(f"\n{phase.upper()}: No features to analyze")
        continue
    
    print(f"\n{phase.upper()}: Analyzing {len(baseline_top_features[phase])} "
          f"features across TRAIN/TEST/WHOLE datasets...")
    
    for rank, (feat_idx, baseline_corr) in enumerate(baseline_top_features[phase], 1):
        print(f"  Feature #{feat_idx} (Rank {rank}, baseline corr: {baseline_corr:+.6f})...")
        
        # Analyze for each dataset type
        for dataset_type in dataset_types:
            results[phase][dataset_type][feat_idx] = {
                'shifts': [],
                'correlations': [],
                'counts': [],
                'baseline_corr': baseline_corr
            }
            
            for shift in time_shifts:
                corr, count = calculate_feature_correlation_at_shift(
                    flow_train_timestamps_base[phase], flow_train_base[phase],
                    flow_test_timestamps_base[phase], flow_test_base[phase],
                    emb_train_timestamps, emb_train,
                    emb_test_timestamps, emb_test,
                    flowmeter_interval, feat_idx, shift, dataset_type
                )
                
                if corr is not None:
                    results[phase][dataset_type][feat_idx]['shifts'].append(shift)
                    results[phase][dataset_type][feat_idx]['correlations'].append(abs(corr))
                    results[phase][dataset_type][feat_idx]['counts'].append(count)
            
            # Convert to arrays
            if len(results[phase][dataset_type][feat_idx]['shifts']) > 0:
                results[phase][dataset_type][feat_idx]['shifts'] = np.array(
                    results[phase][dataset_type][feat_idx]['shifts'])
                results[phase][dataset_type][feat_idx]['correlations'] = np.array(
                    results[phase][dataset_type][feat_idx]['correlations'])
                results[phase][dataset_type][feat_idx]['counts'] = np.array(
                    results[phase][dataset_type][feat_idx]['counts'])
                
                # Find optimal shift for this feature on this dataset
                best_idx = np.argmax(results[phase][dataset_type][feat_idx]['correlations'])
                best_shift = results[phase][dataset_type][feat_idx]['shifts'][best_idx]
                best_corr = results[phase][dataset_type][feat_idx]['correlations'][best_idx]
                improvement = best_corr - abs(baseline_corr)
                print(f"    [{dataset_type.upper():<5}] Optimal shift: {best_shift:+.0f}s, "
                      f"Max |corr|: {best_corr:.4f} (improvement: {improvement:+.4f})")
            else:
                print(f"    [{dataset_type.upper():<5}] No valid data found")

# ============================================================================
# PLOTTING - TIME SHIFT ANALYSIS FOR TOP FEATURES (TRAIN/TEST/WHOLE)
# ============================================================================

print("\n" + "="*70)
print("CREATING PLOTS")
print("="*70)

for phase in phases:
    if len(results[phase]['whole']) == 0:
        print(f"No plots for {phase} - no valid features")
        continue
    
    # Create figure for this phase with 3 rows per feature (train/test/whole)
    n_features = len(results[phase]['whole'])
    n_cols = min(3, n_features)
    n_rows = int(np.ceil(n_features / n_cols)) * 3  # Triple rows for train/test/whole
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 3.5*n_rows))
    if n_features == 1:
        axes = axes.reshape(-1, 1)  # Make 2D array
    elif n_features > 1 and axes.ndim == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle(
        f'{phase.upper()} - Time Shift Analysis (Train/Test/Whole) - Top {n_features} Features',
                 fontsize=14, fontweight='bold', y=0.995)
    
    for plot_idx, feat_idx in enumerate(sorted(results[phase]['whole'].keys())):
        # Calculate row and column
        col_idx = plot_idx % n_cols
        base_row_idx = (plot_idx // n_cols) * 3  # Three rows per feature
        
        row_idx_train = base_row_idx
        row_idx_test = base_row_idx + 1
        row_idx_whole = base_row_idx + 2
        
        # Calculate rank from baseline features
        rank = next(i for i, (f, c) in enumerate(baseline_top_features[phase], 1) if f == feat_idx)
        
        # Colors for different datasets
        ds_colors = {'train': 'blue', 'test': 'orange', 'whole': colors[phase]}
        
        # Plot for each dataset type
        for ds_idx, (dataset_type, row_idx) in enumerate([
            ('train', row_idx_train),
            ('test', row_idx_test),
            ('whole', row_idx_whole)
        ]):
            ax = axes[row_idx, col_idx]
            feat_data = results[phase][dataset_type][feat_idx]
            
            shifts = feat_data['shifts']
            correlations = feat_data['correlations']
            baseline_corr = feat_data['baseline_corr']
            
            if len(correlations) == 0:
                ax.text(0.5, 0.5, f'No data', ha='center', va='center', fontsize=12)
                ax.set_title(f'Feature #{feat_idx} (Rank {rank}) - {dataset_type.upper()}',
                           fontsize=11, fontweight='bold')
                continue
            
            # Plot correlation vs time shift
            ax.plot(shifts, correlations, color=ds_colors[dataset_type], linewidth=2, 
                   marker='o', markersize=3, alpha=0.7)
            
            # Find and mark optimal shift
            best_idx = np.argmax(correlations)
            best_shift = shifts[best_idx]
            best_corr = correlations[best_idx]
            
            ax.axvline(x=best_shift, color='black', linestyle='--', linewidth=1.5, alpha=0.7,
                      label=f'Best: {best_shift:+.0f}s')
            ax.plot(best_shift, best_corr, 'r*', markersize=15, 
                   label=f'Max: {best_corr:.4f}')
            
            # Mark zero shift
            ax.axvline(x=0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5,
                      label='Zero shift')
            
            # Mark baseline correlation
            ax.axhline(y=abs(baseline_corr), color='orange', linestyle='-.', 
                       linewidth=1.5, alpha=0.5, label=f'Baseline: {abs(baseline_corr):.4f}')
            
            ax.set_ylabel('|Correlation|', fontweight='bold', fontsize=9)
            if row_idx == row_idx_whole:
                ax.set_xlabel('Time Shift (s)', fontweight='bold', fontsize=9)
            
            ax.set_title(f'Feature #{feat_idx} (Rank {rank}) - {dataset_type.upper()}',
                       fontsize=10, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.legend(loc='best', fontsize=7)
            ax.set_ylim([0, 1])
    
    # Hide unused subplots
    total_subplots = n_rows * n_cols
    used_subplots = n_features * 3  # Each feature uses 3 subplots
    for idx in range(used_subplots, total_subplots):
        row = idx // n_cols
        col = idx % n_cols
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if SAVE_FIGURES:
        output_file = f'time_shift_analysis_{phase}_train_test_whole_top{n_features}_features.png'
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_file}")
    else:
        plt.show()

# ============================================================================
# SUMMARY TABLE - TRAIN/TEST/WHOLE DATASETS
# ============================================================================

print("\n" + "="*70)
print("SUMMARY - OPTIMAL TIME SHIFTS FOR TOP FEATURES (TRAIN/TEST/WHOLE)")
print("="*70)

for phase in phases:
    print(f"\n{phase.upper()}:")
    print("="*120)
    
    if len(results[phase]['whole']) == 0:
        print("  No valid features analyzed")
        continue
    
    print(f"{'Rank':<6} {'Feature':<10} {'Baseline':<12} {'Dataset':<8} {'Optimal Shift':<16} "
          f"{'Max |Corr|':<15} {'Improvement':<12}")
    print("-"*120)
    
    for rank, (feat_idx, baseline_corr) in enumerate(baseline_top_features[phase], 1):
        # Print once with rank, then for each dataset
        for ds_idx, dataset_type in enumerate(['train', 'test', 'whole']):
            if (feat_idx in results[phase][dataset_type] 
                and len(results[phase][dataset_type][feat_idx]['correlations']) > 0):
                best_idx = np.argmax(results[phase][dataset_type][feat_idx]['correlations'])
                best_shift = results[phase][dataset_type][feat_idx]['shifts'][best_idx]
                best_corr = results[phase][dataset_type][feat_idx]['correlations'][best_idx]
                improvement = best_corr - abs(baseline_corr)
                
                if ds_idx == 0:
                    print(f"{rank:<6} {feat_idx:<10} {abs(baseline_corr):.6f}{'':<4} "
                          f"{dataset_type.upper():<8} {best_shift:+.0f}s{'':<11} "
                          f"{best_corr:.6f}{'':<9} {improvement:+.6f}")
                else:
                    print(f"{'':6} {'':10} {'':12} "
                          f"{dataset_type.upper():<8} {best_shift:+.0f}s{'':<11} "
                          f"{best_corr:.6f}{'':<9} {improvement:+.6f}")
            else:
                if ds_idx == 0:
                    print(f"{rank:<6} {feat_idx:<10} {abs(baseline_corr):.6f}{'':<4} "
                          f"{dataset_type.upper():<8} {'N/A':<16} {'N/A':<15} {'N/A':<12}")
                else:
                    print(f"{'':6} {'':10} {'':12} "
                          f"{dataset_type.upper():<8} {'N/A':<16} {'N/A':<15} {'N/A':<12}")
        print("-"*120)
    
    print("="*120)

print("\nDone!")

