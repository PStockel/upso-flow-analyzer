"""
t-SNE Visualization of Original Embeddings

This script creates t-SNE projections of the complete embedding dataset (train + test)
to visualize high-dimensional sensor data in 2D space. The visualizations reveal
patterns related to dataset splits, temporal evolution, and flow characteristics.

Visualizations:
1. Train/Test split (blue/red markers)
2. Time evolution (colormap showing temporal progression)
3. Gas flow values (colormap showing gas flow rates)
4. Water flow values (colormap showing water flow rates)
5. Oil flow values (colormap showing oil flow rates)

Output: tSNE_original_embeddings_wholeset.png
"""


import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy import stats


# Import common utilities
from sandbox.evaluation_andrey.utils_common import load_embeddings_fa, load_flowdata_from_hdf5_file

# Data folder
DATA_FOLDER = './data/benchmark_datasets/benchmark_july25'

# Import flowanalyzer modules
from flowanalyzer.data.file import DataFile
from flowanalyzer.datastorage.datastoragefactory import create_data_storage

# Import configuration
from sandbox.evaluation_andrey.config_params import (
    SEPARATOR_TIME_CORRECTION_GAS,
    SEPARATOR_TIME_CORRECTION_OIL,
    SEPARATOR_TIME_CORRECTION_WATER,
    SEPARATOR_SAMPLING_INTERVAL_MIN,
    SEPARATOR_SAMPLING_INTERVAL_MAX
)


# ============================================================================
# Map flow values to embedding timestamps
# ============================================================================
def map_flows_to_embeddings(emb_timestamps, flow_data_dict):
    """
    Map flow values to each embedding timestamp.
    For each embedding, find which flow interval it belongs to.
    
    Args:
        emb_timestamps: Array of embedding timestamps
        flow_data_dict: List of [[start_time, end_time], flow_value]
        
    Returns:
        flow_values: Array of flow values aligned with embeddings
    """
    flow_values = np.zeros(len(emb_timestamps))
    
    for i, ts in enumerate(emb_timestamps):
        # Find the flow interval containing this timestamp
        for interval, flow_val in flow_data_dict:
            start, end = interval
            if start <= ts < end:
                flow_values[i] = flow_val
                break
    
    return flow_values


# ============================================================================
# Load flow data from HDF5
# ============================================================================
def load_all_flow_data(storage, filepath, emb_timestamps, flowmeter_interval):
    """Load all phase flow data from HDF5 reference file."""
    reference_file = DataFile(storage=storage,filepath=filepath)
    
    reference_data = load_flowdata_from_hdf5_file(
        flowdata_file=reference_file,
    )
    
    phases = ['gas', 'oil', 'water']
    time_correction = {
        'gas': SEPARATOR_TIME_CORRECTION_GAS,
        'oil': SEPARATOR_TIME_CORRECTION_OIL,
        'water': SEPARATOR_TIME_CORRECTION_WATER
    }
    
    all_flows = {}
    
    for phase in phases:
        if phase not in reference_data:
            print(f"Warning: Phase '{phase}' not found")
            all_flows[phase] = []
            continue
        
        phase_data = reference_data[phase]
        
        # Extract timestamps and flows with time correction
        phase_timestamps = (np.array([ref.timestamp for ref in phase_data]) 
                            + time_correction.get(phase, 0))
        phase_flows = np.array([
            getattr(ref, 'measured_flow', getattr(ref, 'flowrate', 0)) for ref in phase_data
        ])
        
        # Calculate intervals
        phase_intervals = np.diff(phase_timestamps)
        phase_flows = phase_flows[1:]
        phase_timestamps = phase_timestamps[1:]
        
        # Filter by interval thresholds (from config)
        threshold_min = SEPARATOR_SAMPLING_INTERVAL_MIN
        threshold_max = SEPARATOR_SAMPLING_INTERVAL_MAX
        valid_mask = (phase_intervals >= threshold_min) & (phase_intervals <= threshold_max)
        
        phase_intervals = phase_intervals[valid_mask]
        phase_flows = phase_flows[valid_mask]
        phase_timestamps = phase_timestamps[valid_mask]
        
        # Validate embedding counts
        flow_list = []
        for i in range(len(phase_intervals)):
            start_time = phase_timestamps[i] - phase_intervals[i]
            end_time = phase_timestamps[i]
            
            mask = (emb_timestamps >= start_time) & (emb_timestamps < end_time)
            n_embeddings = np.sum(mask)
            expected_n = int(np.round(phase_intervals[i] / flowmeter_interval))
            
            if abs(n_embeddings - expected_n) <= 1:
                flow_list.append([[start_time, end_time], phase_flows[i]])
        
        all_flows[phase] = flow_list
        print(f"Loaded {len(flow_list)} {phase} flow intervals")
    
    return all_flows


# ============================================================================
# MAIN PROCESSING
# ============================================================================

print("\n" + "="*70)
print("LOADING DATA")
print("="*70)

# Create data storage
benchmark_storage = create_data_storage(DATA_FOLDER)

# Load embeddings for both train and test
emb_train_file = 'train_embeddings.hdf5'
emb_test_file = 'test_embeddings.hdf5'

emb_train_timestamps, emb_train = load_embeddings_fa(benchmark_storage, emb_train_file)
emb_test_timestamps, emb_test = load_embeddings_fa(benchmark_storage, emb_test_file)

# Calculate flowmeter measurement interval
train_time_diffs = np.diff(emb_train_timestamps)
outlier_threshold = np.mean(train_time_diffs) + np.std(train_time_diffs)
outlier_indices = np.where(train_time_diffs > outlier_threshold)[0]
cleaned_time_diffs = np.delete(train_time_diffs, outlier_indices)
flowmeter_interval = (stats.mode(cleaned_time_diffs, keepdims=True).mode[0] 
                      if len(cleaned_time_diffs) > 0 else 1.0)
print(f"Flowmeter measurement interval: {flowmeter_interval:.2f} s")

# Load flow data
ref_train_file = 'train_reference_data.hdf5'
ref_test_file = 'test_reference_data.hdf5'

train_flows = load_all_flow_data(benchmark_storage,
                                 ref_train_file, 
                                 emb_train_timestamps, 
                                 flowmeter_interval)
test_flows = load_all_flow_data(benchmark_storage, 
                                ref_test_file, 
                                emb_test_timestamps, 
                                flowmeter_interval)

print("\n" + "="*70)
print("COMBINING DATASETS")
print("="*70)

# Combine embeddings
emb_all_timestamps = np.concatenate([emb_train_timestamps, emb_test_timestamps])
emb_all = np.vstack([emb_train, emb_test])
n_train = len(emb_train_timestamps)
n_test = len(emb_test_timestamps)

print(f"Total embeddings: {len(emb_all)} (Train: {n_train}, Test: {n_test})")

# Map flow values to all embeddings
print("\nMapping flow values to embeddings...")
gas_train_mapped = map_flows_to_embeddings(emb_train_timestamps, train_flows['gas'])
gas_test_mapped = map_flows_to_embeddings(emb_test_timestamps, test_flows['gas'])
gas_all = np.concatenate([gas_train_mapped, gas_test_mapped])

oil_train_mapped = map_flows_to_embeddings(emb_train_timestamps, train_flows['oil'])
oil_test_mapped = map_flows_to_embeddings(emb_test_timestamps, test_flows['oil'])
oil_all = np.concatenate([oil_train_mapped, oil_test_mapped])

water_train_mapped = map_flows_to_embeddings(emb_train_timestamps, train_flows['water'])
water_test_mapped = map_flows_to_embeddings(emb_test_timestamps, test_flows['water'])
water_all = np.concatenate([water_train_mapped, water_test_mapped])

print("\n" + "="*70)
print("RUNNING t-SNE")
print("="*70)

# Run t-SNE
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, verbose=1)
embeddings_2d = tsne.fit_transform(emb_all)

print("\n" + "="*70)
print("CREATING VISUALIZATION")
print("="*70)

# Create figure with 5 subplots
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()

# 1. Train/Test split
ax = axes[0]
scatter_train = ax.scatter(embeddings_2d[:n_train, 0], embeddings_2d[:n_train, 1], 
                          c='blue', s=5, alpha=0.5, label='Train')
scatter_test = ax.scatter(embeddings_2d[n_train:, 0], embeddings_2d[n_train:, 1], 
                         c='red', s=5, alpha=0.5, label='Test')
ax.set_title('Train/Test Split', fontsize=14, fontweight='bold')
ax.set_xlabel('t-SNE Component 1')
ax.set_ylabel('t-SNE Component 2')
ax.legend()
ax.grid(True, alpha=0.3)

# 2. Time evolution
ax = axes[1]
# Normalize time to [0, 1]
time_normalized = ((emb_all_timestamps - emb_all_timestamps.min()) 
                   / (emb_all_timestamps.max() - emb_all_timestamps.min()))
scatter = ax.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                    c=time_normalized, s=5, alpha=0.6, cmap='viridis')
ax.set_title('Time Evolution', fontsize=14, fontweight='bold')
ax.set_xlabel('t-SNE Component 1')
ax.set_ylabel('t-SNE Component 2')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Normalized Time', rotation=270, labelpad=20)
ax.grid(True, alpha=0.3)

# 3. Gas flow
ax = axes[2]
# Only plot points with non-zero flow
gas_mask = gas_all > 0
scatter = ax.scatter(embeddings_2d[~gas_mask, 0], embeddings_2d[~gas_mask, 1], 
                    c='lightgray', s=3, alpha=0.3, label='No data')
scatter = ax.scatter(embeddings_2d[gas_mask, 0], embeddings_2d[gas_mask, 1], 
                    c=gas_all[gas_mask], s=10, alpha=0.7, cmap='Reds')
ax.set_title('Gas Flow', fontsize=14, fontweight='bold')
ax.set_xlabel('t-SNE Component 1')
ax.set_ylabel('t-SNE Component 2')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Gas Flow', rotation=270, labelpad=20)
ax.grid(True, alpha=0.3)

# 4. Water flow
ax = axes[3]
water_mask = water_all > 0
scatter = ax.scatter(embeddings_2d[~water_mask, 0], embeddings_2d[~water_mask, 1], 
                    c='lightgray', s=3, alpha=0.3, label='No data')
scatter = ax.scatter(embeddings_2d[water_mask, 0], embeddings_2d[water_mask, 1], 
                    c=water_all[water_mask], s=10, alpha=0.7, cmap='Blues')
ax.set_title('Water Flow', fontsize=14, fontweight='bold')
ax.set_xlabel('t-SNE Component 1')
ax.set_ylabel('t-SNE Component 2')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Water Flow', rotation=270, labelpad=20)
ax.grid(True, alpha=0.3)

# 5. Oil flow
ax = axes[4]
oil_mask = oil_all > 0
scatter = ax.scatter(embeddings_2d[~oil_mask, 0], embeddings_2d[~oil_mask, 1], 
                    c='lightgray', s=3, alpha=0.3, label='No data')
scatter = ax.scatter(embeddings_2d[oil_mask, 0], embeddings_2d[oil_mask, 1], 
                    c=oil_all[oil_mask], s=10, alpha=0.7, cmap='Greens')
ax.set_title('Oil Flow', fontsize=14, fontweight='bold')
ax.set_xlabel('t-SNE Component 1')
ax.set_ylabel('t-SNE Component 2')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Oil Flow', rotation=270, labelpad=20)
ax.grid(True, alpha=0.3)

# Hide the 6th subplot
axes[5].axis('off')

# Overall title
fig.suptitle('t-SNE Projection of Original Embeddings - Whole Dataset', 
             fontsize=16, fontweight='bold')

plt.tight_layout()

# Save
output_file = 'tsne_original_whole_embeddings_dataset.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\nSaved: {output_file}")
plt.show()

print("\nDone!")
