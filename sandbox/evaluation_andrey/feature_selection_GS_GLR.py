"""
Gram-Schmidt Orthogonalization-Based Feature Selection for Flow Analysis

This script:
1. Loads flow data and embeddings (train + test)
2. Filters flow data based on separator sampling intervals (min/max from config)
3. Integrates flowmeter embeddings over flow measurement intervals
4. Applies Gram-Schmidt orthogonalization to select features with highest correlation to flow
5. Saves reduced features and transformation model for later use
6. Visualizes results with t-SNE projections
7. Compares original vs Gram-Schmidt features
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.manifold import TSNE

from sandbox.evaluation_andrey.utils_common import (
    integrate_embeddings,
    load_data_interval,
    load_dataset, 
    pair_oil_water_measurements,
    print_section_header
)
from sandbox.evaluation_andrey.gramschmidt import (
    gram_schmidt_feature_selection,
    apply_gram_schmidt_transformation
)

from sandbox.evaluation_andrey.config_params import N_GS_COMPONENTS

SAVE_FEATURES = False  # Set to True to save reduced features and model
SAVE_FIGURE = False  # Set to True to save the comparison figure
LOAD_DATASET = False  # Set to True to load composed dataset; False to load data interval 

# Data folder
DATA_FOLDER = './data/benchmark_datasets/benchmark_july25'
# Load embeddings for both train and test
emb_train_file = 'train_embeddings.hdf5'
emb_test_file = 'test_embeddings.hdf5'
reference_train_file = 'train_reference_data.hdf5'
reference_test_file = 'test_reference_data.hdf5'

# Define sensor, separator IDs and interval for which data should be loaded
sensor_id = "rofm-n01-0006"
separator_id = "LCU_Foster_Separator_801"
reference_id = "LCU_Foster_Separator_801"
input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
input_base_path = "az://results"
reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")
start_time_train = "2025-10-01 00:00:00"
stop_time_train = "2025-11-01 00:00:00"
start_time_test = "2025-11-01 00:00:00"
stop_time_test = "2025-12-01 00:00:00"






# ============================================================================
# MAIN PROCESSING
# ============================================================================

print("\n" + "="*70)
print("GRAM-SCHMIDT FEATURE REDUCTION FOR FLOW ANALYSIS")
print("="*70)

if LOAD_DATASET == True:
    emb_train_timestamps, emb_train, oil_train, water_train, gas_train = load_dataset(
        data_folder=DATA_FOLDER,
        emb_file=emb_train_file,
        ref_file=reference_train_file)
    emb_test_timestamps, emb_test, oil_test, water_test, gas_test = load_dataset(
        data_folder=DATA_FOLDER,
        emb_file=emb_test_file,
        ref_file=reference_test_file)
else:
    emb_train_timestamps, emb_train, oil_train, water_train, gas_train = load_data_interval(
        reference_path=reference_output_base_path,
        reference_id=reference_id,
        sensor_data_path=input_base_path,
        sensor_id=sensor_id,
        experiment_id=separator_id,
        start_time=start_time_train,
        stop_time=stop_time_train
    )
    emb_test_timestamps, emb_test, oil_test, water_test, gas_test = load_data_interval(
        reference_path=reference_output_base_path,
        reference_id=reference_id,
        sensor_data_path=input_base_path,
        sensor_id=sensor_id,
        experiment_id=separator_id,
        start_time=start_time_test,
        stop_time=stop_time_test
    )
# Pair oil and water to create liquid and ratio
print("\nPairing oil and water measurements...")
print("Train set:")
paired_train = pair_oil_water_measurements(oil_train, water_train)
print("Test set:")
paired_test = pair_oil_water_measurements(oil_test, water_test)

# Define new phases
phases = ['gas', 'liquid', 'ratio']
flow_data_train = {
    'gas': gas_train,
    'liquid': paired_train['liquid'],
    'ratio': paired_train['ratio']
}
flow_data_test = {
    'gas': gas_test,
    'liquid': paired_test['liquid'],
    'ratio': paired_test['ratio']
}

print_section_header("INTEGRATING EMBEDDINGS OVER FLOW INTERVALS")

# For each phase, integrate embeddings and combine train+test
integrated_features_combined = {}
flow_values_combined = {}
flow_times_combined = {}
train_sizes = {}

for phase in phases:
    # Integrate train embeddings
    integrated_train = integrate_embeddings(flow_data_train[phase], emb_train_timestamps, emb_train)
    
    # Integrate test embeddings
    integrated_test = integrate_embeddings(flow_data_test[phase], emb_test_timestamps, emb_test)
    
    # Combine features
    integrated_combined = np.vstack([integrated_train, integrated_test])
    
    # Combine flow data
    flow_combined = flow_data_train[phase] + flow_data_test[phase]
    
    # Store combined data
    integrated_features_combined[phase] = integrated_combined
    flow_values_combined[phase] = np.array([f[1] for f in flow_combined])
    flow_times_combined[phase] = np.array([f[0][1] for f in flow_combined])  # Use end time
    
    # Remember train size for later
    train_sizes[phase] = len(flow_data_train[phase])
    
    print(f"{phase:8s}: Train={len(flow_data_train[phase]):4d}, "
          f"Test={len(flow_data_test[phase]):4d}, "
          f"Combined={len(flow_combined):4d}, "
          f"Features shape={integrated_combined.shape}")

# ============================================================================
# ANALYZE ORIGINAL FEATURE CORRELATIONS WITH FLOW
# ============================================================================

print("\n" + "="*70)
print("ORIGINAL FEATURE CORRELATIONS WITH FLOW (TOP 10 PER PHASE)")
print("="*70)
print("NOTE: Correlations calculated on TRAINING DATA ONLY")
print("="*70)

original_correlations = {}

for phase in phases:
    # Use TRAINING data only for correlation analysis (to match Gram-Schmidt selection)
    train_size = train_sizes[phase]
    features = integrated_features_combined[phase][:train_size]
    flow_values = flow_values_combined[phase][:train_size]
    n_features = features.shape[1]
    
    print(f"\n{phase.upper()}:")
    print("-" * 50)
    print(f"{'Rank':<6} {'Feature Index':<15} {'Correlation':<20}")
    print("-" * 50)
    
    # Calculate correlation for all features
    correlations = []
    for i in range(n_features):
        feature_col = features[:, i]
        if np.std(feature_col) > 1e-10:
            corr = np.corrcoef(flow_values, feature_col)[0, 1]
            if not np.isnan(corr):
                correlations.append((i, corr))
    
    # Sort by absolute correlation
    correlations.sort(key=lambda x: abs(x[1]), reverse=True)
    
    # Store top 10
    original_correlations[phase] = correlations[:10]
    
    # Print top 10
    for rank, (feat_idx, corr) in enumerate(correlations[:10], 1):
        print(f"{rank:<6} {feat_idx:<15} {corr:+.6f}")
    
    print("-" * 50)
    print(f"Total features analyzed: {len(correlations)}")

# ============================================================================
# APPLY GRAM-SCHMIDT FEATURE SELECTION TO EACH PHASE
# ============================================================================

print("\n" + "="*70)
print("APPLYING GRAM-SCHMIDT FEATURE SELECTION")
print("="*70)
print(f"Configuration:")
print(f"  Target components: {N_GS_COMPONENTS}")

gs_results = {}

for phase in phases:
    print(f"\n{'='*70}")
    print(f"Processing {phase.upper()}")
    print(f"{'='*70}")
    
    # Get train data only for feature selection
    train_size = train_sizes[phase]
    features_train = integrated_features_combined[phase][:train_size]
    flow_values_train = flow_values_combined[phase][:train_size]
    
    # Apply Gram-Schmidt on training data
    reduced_features_train, transformation_data = gram_schmidt_feature_selection(
        features_train,
        flow_values_train,
        n_components=N_GS_COMPONENTS,
        phase_name=phase.upper()
    )
    
    # Apply transformation to test data
    features_test = integrated_features_combined[phase][train_size:]
    if len(features_test) > 0:
        reduced_features_test = apply_gram_schmidt_transformation(
            features_test,
            transformation_data,
            phase_name=f"{phase.upper()} TEST"
        )
        
        # Combine train and test reduced features
        reduced_features_combined = np.vstack([reduced_features_train, reduced_features_test])
    else:
        reduced_features_combined = reduced_features_train
    
    gs_results[phase] = {
        'reduced_features': reduced_features_combined,
        'transformation_data': transformation_data,
        'original_features': integrated_features_combined[phase],
        'flow_values': flow_values_combined[phase],
        'train_reduced': reduced_features_train,
        'test_reduced': reduced_features_test if len(features_test) > 0 else None
    }
    
# ============================================================================
# SUMMARY - ORIGINAL vs GRAM-SCHMIDT FEATURES COMPARISON
# ============================================================================

print("\n" + "="*70)
print("SUMMARY - ORIGINAL vs GRAM-SCHMIDT FEATURES COMPARISON")
print("="*70)

for phase in phases:
    print(f"\n{phase.upper()}:")
    print("=" * 70)
    
    # Get train and test sizes
    train_size = train_sizes[phase]
    test_size = len(gs_results[phase]['flow_values']) - train_size
    
    # Calculate actual number of GS components
    n_gs_components = gs_results[phase]['reduced_features'].shape[1]
    
    # Get original top 10 correlations for display (already on training data)
    orig_top_10 = original_correlations[phase][:10]
    
    # Get GS reduced features and flow values
    reduced_features_train = gs_results[phase]['train_reduced']
    flow_values_train = gs_results[phase]['flow_values'][:train_size]
    
    reduced_features_test = gs_results[phase]['test_reduced']
    flow_values_test = gs_results[phase]['flow_values'][train_size:]
    
    # Calculate correlations for GS components on TRAIN data
    gs_train_corr = []
    n_to_show = min(10, n_gs_components)
    for i in range(n_to_show):
        gs_values = reduced_features_train[:, i]
        if np.std(gs_values) > 1e-10:
            corr = np.corrcoef(flow_values_train, gs_values)[0, 1]
            if not np.isnan(corr):
                gs_train_corr.append((i, corr))
    
    # Calculate correlations for GS components on TEST data (if exists)
    gs_test_corr = []
    if reduced_features_test is not None and len(reduced_features_test) > 0:
        for i in range(n_to_show):
            gs_values = reduced_features_test[:, i]
            if np.std(gs_values) > 1e-10:
                corr = np.corrcoef(flow_values_test, gs_values)[0, 1]
                if not np.isnan(corr):
                    gs_test_corr.append((i, corr))
    
    # Print table with train and test correlations
    print(f"\n{'Rank':<6} {'Feature':<10} {'Train Corr':<15} {'GS':<8}"
          f" {'Train Corr':<15} {'Test Corr':<15}")
    print("-" * 70)
    
    max_rows = max(len(orig_top_10), len(gs_train_corr))
    for i in range(max_rows):
        rank = i + 1
        
        # Original features data (train)
        if i < len(orig_top_10):
            feat_idx, train_corr = orig_top_10[i]
            orig_str = f"{feat_idx:<10} {train_corr:+.6f}"
        else:
            orig_str = f"{'-':<10} {'N/A':<15}"
        
        # GS features data (train and test)
        if i < len(gs_train_corr):
            gs_idx, train_corr = gs_train_corr[i]
            gs_train_str = f"GS{gs_idx+1:<6} {train_corr:+.6f}"
            
            # Test correlation
            if i < len(gs_test_corr):
                _, test_corr = gs_test_corr[i]
                gs_test_str = f"{test_corr:+.6f}"
            else:
                gs_test_str = "N/A"
        else:
            gs_train_str = f"{'-':<8} {'N/A':<15}"
            gs_test_str = "N/A"
        
        print(f"{rank:<6} {orig_str:<25} {gs_train_str:<23} {gs_test_str:<15}")
    
    print(f"\nDataset sizes: Train={train_size}, Test={test_size}")



# ============================================================================
# CORRELATION COMPARISON: TRAIN vs TEST DATASETS
# ============================================================================

print("\n" + "="*70)
print("GRAM-SCHMIDT FEATURE CORRELATIONS: TRAIN vs TEST COMPARISON")
print("="*70)

for phase in phases:
    print(f"\n{phase.upper()}:")
    print("=" * 80)
    
    train_size = train_sizes[phase]
    test_size = len(flow_values_combined[phase]) - train_size
    
    if test_size == 0:
        print("  No test data available for this phase.")
        continue
    
    # Get train and test reduced features
    reduced_train = gs_results[phase]['train_reduced']
    reduced_test = gs_results[phase]['test_reduced']
    
    # Get train and test flow values
    flow_train = flow_values_combined[phase][:train_size]
    flow_test = flow_values_combined[phase][train_size:]
    
    n_components = reduced_train.shape[1]
    
    # Calculate correlations for each component
    train_correlations = []
    test_correlations = []
    
    for i in range(n_components):
        # Train correlation
        train_feature = reduced_train[:, i]
        if np.std(train_feature) > 1e-10:
            train_corr = np.corrcoef(train_feature, flow_train)[0, 1]
            if np.isnan(train_corr):
                train_corr = 0.0
        else:
            train_corr = 0.0
        train_correlations.append(train_corr)
        
        # Test correlation
        test_feature = reduced_test[:, i]
        if np.std(test_feature) > 1e-10:
            test_corr = np.corrcoef(test_feature, flow_test)[0, 1]
            if np.isnan(test_corr):
                test_corr = 0.0
        else:
            test_corr = 0.0
        test_correlations.append(test_corr)
    
    # Print comparison table
    print(f"\n{'Component':<12} {'Train Corr':<15} {'Test Corr':<15} {'Difference':<15}")
    print("-" * 55)
    
    for i in range(n_components):
        train_corr = train_correlations[i]
        test_corr = test_correlations[i]
        diff = train_corr - test_corr
        
        print(f"{i:<12} {train_corr:+.6f}{'':<7} {test_corr:+.6f}{'':<7} {diff:+.6f}")
    
    print("-" * 55)
    
    # Calculate summary statistics
    avg_train = np.mean(train_correlations)
    avg_test = np.mean(test_correlations)
    avg_diff = avg_train - avg_test
    
    print(f"{'AVERAGE':<12} {avg_train:+.6f}{'':<7} {avg_test:+.6f}{'':<7} {avg_diff:+.6f}")
    print(f"\nTrain samples: {train_size}, Test samples: {test_size}")
    
    # Calculate correlation of correlations (stability measure)
    if len(train_correlations) > 1:
        corr_of_corrs = np.corrcoef(
            [abs(c) for c in train_correlations], 
            [abs(c) for c in test_correlations]
        )[0, 1]
        print(f"Correlation stability (corr of |correlations|): {corr_of_corrs:.6f}")
# ============================================================================
# SAVE GRAM-SCHMIDT MODELS AND REDUCED FEATURES
# ============================================================================

if SAVE_FEATURES == True:

    print("\n" + "="*70)
    print("SAVING GRAM-SCHMIDT MODELS AND REDUCED FEATURES")
    print("="*70)

    for phase in phases:
        # Save Gram-Schmidt transformation data
        model_filename = f'gs_model_{phase}.pkl'
        with open(model_filename, 'wb') as f:
            pickle.dump({
                'transformation_data': gs_results[phase]['transformation_data'],
                'n_components': N_GS_COMPONENTS
            }, f)
        print(f"Saved Gram-Schmidt model: {model_filename}")
        
        # Save reduced features
        features_filename = f'gs_features_{phase}.npz'
        np.savez(
            features_filename,
            reduced_features=gs_results[phase]['reduced_features'],
            flow_values=gs_results[phase]['flow_values'],
            flow_times=flow_times_combined[phase],
            train_size=train_sizes[phase]
        )
        print(f"Saved reduced features: {features_filename}")

# ============================================================================
# SUMMARY - ORIGINAL vs GRAM-SCHMIDT FEATURES COMPARISON
# ============================================================================

print("\n" + "="*70)
print("SUMMARY - ORIGINAL vs GRAM-SCHMIDT FEATURES COMPARISON")
print("="*70)
print("NOTE: Correlations calculated on TRAINING DATA ONLY")
print("="*70)

for phase in phases:
    print(f"\n{phase.upper()}:")
    print("=" * 70)
    
    # Get training data only for fair comparison
    train_size = train_sizes[phase]
    
    # Calculate actual number of GS components
    n_gs_components = gs_results[phase]['train_reduced'].shape[1]
    
    # Get original top 10 correlations for display
    orig_top_10 = original_correlations[phase][:10]
    
    # Use TRAINING reduced features and flow values
    reduced_features = gs_results[phase]['train_reduced']
    flow_values = flow_values_combined[phase][:train_size]
    
    # Take first N GS components (up to 10)
    gs_first_n = []
    n_to_show = min(10, n_gs_components)
    for i in range(n_to_show):
        gs_values = reduced_features[:, i]
        if np.std(gs_values) > 1e-10:
            corr = np.corrcoef(flow_values, gs_values)[0, 1]
            if not np.isnan(corr):
                gs_first_n.append((i, corr))
    
    # Print table (top 10 original features vs first N GS components)
    print(f"\n{'Rank':<6} {'Feature Index':<15} {'Correlation':<18} {'GS Index':<12} "
          f"{'Correlation':<18}")
    print("-" * 70)
    
    max_rows = max(len(orig_top_10), len(gs_first_n))
    for i in range(max_rows):
        rank = i + 1
        
        # Original features data
        if i < len(orig_top_10):
            feat_idx, corr = orig_top_10[i]
            feat_str = f"{feat_idx:<15} {corr:+.6f}"
        else:
            feat_str = f"{'-':<15} {'N/A':<18}"
        
        # GS features data (first N in order)
        if i < len(gs_first_n):
            gs_idx, gs_corr = gs_first_n[i]
            gs_str = f"{gs_idx:<12} {gs_corr:+.6f}"
        else:
            gs_str = f"{'-':<12} {'N/A':<18}"
        
        print(f"{rank:<6} {feat_str:<33} {gs_str}")

# ============================================================================
# t-SNE VISUALIZATION - ORIGINAL vs GRAM-SCHMIDT FEATURES (TRAIN DATASET)
# ============================================================================

print("\n" + "="*70)
print("CREATING t-SNE VISUALIZATIONS (TRAIN DATASET)")
print("="*70)

# Create figure with 4 rows x 2 columns with improved spacing
fig, axes = plt.subplots(4, 2, figsize=(18, 24))
fig.subplots_adjust(top=0.96)  # Add more space at top for title
colors_map = {'gas': 'red', 'liquid': 'green', 'ratio': 'blue'}

# Store embeddings for 4th row (time-colored plots)
all_embeddings_orig = []
all_embeddings_gs = []

for idx, phase in enumerate(phases):
    print(f"\nProcessing {phase.upper()}...")
    
    # Get train data only
    train_size = train_sizes[phase]
    
    # Original features - select top N best features
    orig_correlations = original_correlations[phase]
    n_top_orig = min(N_GS_COMPONENTS, len(orig_correlations))
    top_feature_indices = [feat_idx for feat_idx, _ in orig_correlations[:n_top_orig]]
    
    original_features = integrated_features_combined[phase][:train_size, top_feature_indices]
    
    # Gram-Schmidt features - select first N components
    gs_features = gs_results[phase]['reduced_features'][:train_size, :N_GS_COMPONENTS]
    
    # Flow values for coloring
    flow_values = flow_values_combined[phase][:train_size]
    
    # Sample numbers (time index) for 4th row
    sample_numbers = np.arange(train_size)
    
    # Apply t-SNE to original features
    print(f"  Applying t-SNE to top {n_top_orig} original features...")
    tsne_orig = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embedding_orig = tsne_orig.fit_transform(original_features)
    
    # Apply t-SNE to Gram-Schmidt features
    print(f"  Applying t-SNE to {gs_features.shape[1]} Gram-Schmidt components...")
    tsne_gs = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embedding_gs = tsne_gs.fit_transform(gs_features)
    
    # Store embeddings with phase info for 4th row
    all_embeddings_orig.append((embedding_orig, sample_numbers, phase))
    all_embeddings_gs.append((embedding_gs, sample_numbers, phase))
    
    # Plot original features colored by flow (left column, rows 0-2)
    ax_orig = axes[idx, 0]
    scatter_orig = ax_orig.scatter(embedding_orig[:, 0], embedding_orig[:, 1], 
                                   c=flow_values, cmap='viridis', 
                                   s=30, alpha=0.7, edgecolors='k', linewidth=0.3)
    ax_orig.set_xlabel('t-SNE Component 1', fontweight='bold', fontsize=12)
    ax_orig.set_ylabel('t-SNE Component 2', fontweight='bold', fontsize=12)
    ax_orig.set_title(f'{phase.upper()} - Top {n_top_orig} Original Features', 
                     fontsize=13, fontweight='bold', pad=10)
    ax_orig.grid(True, alpha=0.3, linestyle='--')
    cbar_orig = plt.colorbar(scatter_orig, ax=ax_orig, fraction=0.046, pad=0.04)
    cbar_orig.set_label('Flow Value', fontweight='bold', fontsize=10)
    
    # Plot Gram-Schmidt features colored by flow (right column, rows 0-2)
    ax_gs = axes[idx, 1]
    scatter_gs = ax_gs.scatter(embedding_gs[:, 0], embedding_gs[:, 1], 
                                c=flow_values, cmap='viridis', 
                                s=30, alpha=0.7, edgecolors='k', linewidth=0.3)
    ax_gs.set_xlabel('t-SNE Component 1', fontweight='bold', fontsize=12)
    ax_gs.set_ylabel('t-SNE Component 2', fontweight='bold', fontsize=12)
    ax_gs.set_title(f'{phase.upper()} - First {gs_features.shape[1]} Gram-Schmidt Components', 
                    fontsize=13, fontweight='bold', pad=10)
    ax_gs.grid(True, alpha=0.3, linestyle='--')
    cbar_gs = plt.colorbar(scatter_gs, ax=ax_gs, fraction=0.046, pad=0.04)
    cbar_gs.set_label('Flow Value', fontweight='bold', fontsize=10)

# 4th row: Combined plots colored by sample number (time)
print("\nCreating combined time-colored plots...")

# Left plot (4th row): Original features colored by time
ax_time_orig = axes[3, 0]
for embedding_orig, sample_numbers, phase in all_embeddings_orig:
    ax_time_orig.scatter(embedding_orig[:, 0], embedding_orig[:, 1], 
                        c=sample_numbers, cmap='plasma', 
                        s=30, alpha=0.7, edgecolors='k', linewidth=0.3,
                        label=phase.upper())
ax_time_orig.set_xlabel('t-SNE Component 1', fontweight='bold', fontsize=12)
ax_time_orig.set_ylabel('t-SNE Component 2', fontweight='bold', fontsize=12)
ax_time_orig.set_title('Combined Phases - Original Features (Colored by Sample Number)', 
                      fontsize=13, fontweight='bold', pad=10)
ax_time_orig.grid(True, alpha=0.3, linestyle='--')
ax_time_orig.legend(loc='upper right', fontsize=10, framealpha=0.9)

# Right plot (4th row): Gram-Schmidt features colored by time
ax_time_gs = axes[3, 1]
for embedding_gs, sample_numbers, phase in all_embeddings_gs:
    scatter_time = ax_time_gs.scatter(embedding_gs[:, 0], embedding_gs[:, 1], 
                                      c=sample_numbers, cmap='plasma', 
                                      s=30, alpha=0.7, edgecolors='k', linewidth=0.3,
                                      label=phase.upper())
ax_time_gs.set_xlabel('t-SNE Component 1', fontweight='bold', fontsize=12)
ax_time_gs.set_ylabel('t-SNE Component 2', fontweight='bold', fontsize=12)
ax_time_gs.set_title('Combined Phases - Gram-Schmidt Features (Colored by Sample Number)', 
                     fontsize=13, fontweight='bold', pad=10)
ax_time_gs.grid(True, alpha=0.3, linestyle='--')
ax_time_gs.legend(loc='upper right', fontsize=10, framealpha=0.9)
cbar_time = plt.colorbar(scatter_time, ax=ax_time_gs, fraction=0.046, pad=0.04)
cbar_time.set_label('Sample Number (Time)', fontweight='bold', fontsize=10)

# Adjust spacing to prevent overlaps
plt.tight_layout(rect=[0, 0, 1, 0.96])

fig.suptitle('t-SNE Projections - Original vs Gram-Schmidt Features (Training Dataset)', 
             fontsize=16, fontweight='bold', y=0.985)


if SAVE_FIGURE == True:
    # Save in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_file = os.path.join(script_dir, 'tsne_original_vs_gs_GLR_train.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"\nSaved: {output_file}")
    plt.close(fig)
else:
    plt.show()

print("\n" + "="*70)
print("\nDone!")
