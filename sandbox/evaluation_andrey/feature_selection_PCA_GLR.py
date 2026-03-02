"""
PCA-Based Feature Reduction for Flow Analysis (Gas, Liquid, Ratio)

This script:
1. Loads flow data and embeddings (train + test)
2. Pairs oil and water measurements to compute liquid and ratio flows
3. Filters flow data based on separator sampling intervals (min/max from config)
4. Integrates flowmeter embeddings over flow measurement intervals
5. Applies PCA to reduce dimensionality to N components (from config)
6. Saves reduced features and PCA model for later use
7. Visualizes explained variance and correlation with flows
8. Compares train vs test correlation coefficients
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.manifold import TSNE



from sandbox.evaluation_andrey.utils_common import (
    apply_pca_transformation,
    integrate_embeddings,
    load_data_interval,
    load_dataset, 
    pair_oil_water_measurements,
    pca_feature_reduction,
    print_section_header
)


from sandbox.evaluation_andrey.config_params import N_PCA_COMPONENTS

SAVE_FEATURES = False  # Set to True to save reduced features and model
SAVE_FIGURE = False  # Set to True to save the comparison figure
LOAD_DATASET = False  # Set to True to load dataset; False to skip loading

# Data folder
DATA_FOLDER = './data/benchmark_datasets/benchmark_july25'
# Load embeddings for both train and test
emb_train_file = 'train_embeddings.hdf5'
emb_test_file = 'test_embeddings.hdf5'
reference_train_file = 'train_reference_data.hdf5'
reference_test_file = 'test_reference_data.hdf5'

sensor_id = "rofm-n01-0006"
experiment_id = "LCU_Foster_Separator_801_ematresnet_260212"
reference_id = "LCU_Foster_Separator_801"
input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")
start_time_train = "2025-10-01 00:00:00"
stop_time_train = "2025-11-01 00:00:00"
start_time_test = "2025-11-01 00:00:00"
stop_time_test = "2025-12-01 00:00:00"



# ============================================================================
# MAIN PROCESSING
# ============================================================================

print("\n" + "="*70)
print("PCA FEATURE REDUCTION FOR FLOW ANALYSIS")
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
        experiment_id=experiment_id,
        start_time=start_time_train,
        stop_time=stop_time_train
    )
    emb_test_timestamps, emb_test, oil_test, water_test, gas_test = load_data_interval(
        reference_path=reference_output_base_path,
        reference_id=reference_id,
        sensor_data_path=input_base_path,
        sensor_id=sensor_id,
        experiment_id=experiment_id,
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

original_correlations = {}

for phase in phases:
    # Use TRAINING data only for correlation analysis (to match PCA selection)
    train_size = train_sizes[phase]
    features = integrated_features_combined[phase][:train_size]
    flow_values = flow_values_combined[phase][:train_size]
    n_features = features.shape[1]
    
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

# ============================================================================
# APPLY PCA FEATURE REDUCTION TO EACH PHASE
# ============================================================================

pca_results = {}

for phase in phases:
    # Get train data only for feature reduction
    train_size = train_sizes[phase]
    features_train = integrated_features_combined[phase][:train_size]
    flow_values_train = flow_values_combined[phase][:train_size]
    
    # Apply PCA on training data
    reduced_features_train, pca_model = pca_feature_reduction(
        features_train,
        n_components=N_PCA_COMPONENTS,
        phase_name=phase.upper()
    )
    
    # Apply transformation to test data
    features_test = integrated_features_combined[phase][train_size:]
    if len(features_test) > 0:
        reduced_features_test = apply_pca_transformation(
            features_test,
            pca_model,
            phase_name=f"{phase.upper()} TEST"
        )
        
        # Combine train and test reduced features
        reduced_features_combined = np.vstack([reduced_features_train, reduced_features_test])
    else:
        reduced_features_combined = reduced_features_train
    
    pca_results[phase] = {
        'reduced_features': reduced_features_combined,
        'pca_model': pca_model,
        'original_features': integrated_features_combined[phase],
        'flow_values': flow_values_combined[phase],
        'train_reduced': reduced_features_train,
        'test_reduced': reduced_features_test if len(features_test) > 0 else None
    }

if SAVE_FEATURES == True:
    # ============================================================================
    # SAVE PCA MODELS AND REDUCED FEATURES
    # ============================================================================

    for phase in phases:
        # Save PCA model data
        model_filename = f'pca_model_{phase}.pkl'
        with open(model_filename, 'wb') as f:
            pickle.dump({
                'pca_model': pca_results[phase]['pca_model'],
                'n_components': N_PCA_COMPONENTS
            }, f)
        
        # Save reduced features
        features_filename = f'pca_features_{phase}.npz'
        np.savez(
            features_filename,
            reduced_features=pca_results[phase]['reduced_features'],
            flow_values=pca_results[phase]['flow_values'],
            flow_times=flow_times_combined[phase],
            train_size=train_sizes[phase]
        )

# ============================================================================
# SUMMARY - ORIGINAL vs PCA FEATURES COMPARISON
# ============================================================================

print("\n" + "="*70)
print("SUMMARY - ORIGINAL vs PCA FEATURES COMPARISON")
print("="*70)

for phase in phases:
    print(f"\n{phase.upper()}:")
    print("=" * 70)
    
    # Get train and test sizes
    train_size = train_sizes[phase]
    test_size = len(pca_results[phase]['flow_values']) - train_size
    
    # Calculate actual number of PCA components
    n_pca_components = pca_results[phase]['reduced_features'].shape[1]
    
    # Get original top 10 correlations for display (already on training data)
    orig_top_10 = original_correlations[phase][:10]
    
    # Get PCA reduced features and flow values
    reduced_features_train = pca_results[phase]['train_reduced']
    flow_values_train = pca_results[phase]['flow_values'][:train_size]
    
    reduced_features_test = pca_results[phase]['test_reduced']
    flow_values_test = pca_results[phase]['flow_values'][train_size:]
    
    # Calculate correlations for PCA components on TRAIN data
    pca_train_corr = []
    n_to_show = min(10, n_pca_components)
    for i in range(n_to_show):
        pca_values = reduced_features_train[:, i]
        if np.std(pca_values) > 1e-10:
            corr = np.corrcoef(flow_values_train, pca_values)[0, 1]
            if not np.isnan(corr):
                pca_train_corr.append((i, corr))
    
    # Calculate correlations for PCA components on TEST data (if exists)
    pca_test_corr = []
    if reduced_features_test is not None and len(reduced_features_test) > 0:
        for i in range(n_to_show):
            pca_values = reduced_features_test[:, i]
            if np.std(pca_values) > 1e-10:
                corr = np.corrcoef(flow_values_test, pca_values)[0, 1]
                if not np.isnan(corr):
                    pca_test_corr.append((i, corr))
    
    # Print table with train and test correlations
    print(f"\n{'Rank':<6} {'Feature':<10} {'Train Corr':<15} {'PCA':<8} {'Train Corr':<15}"
          f" {'Test Corr':<15}")
    print("-" * 70)
    
    max_rows = max(len(orig_top_10), len(pca_train_corr))
    for i in range(max_rows):
        rank = i + 1
        
        # Original features data (train)
        if i < len(orig_top_10):
            feat_idx, train_corr = orig_top_10[i]
            orig_str = f"{feat_idx:<10} {train_corr:+.6f}"
        else:
            orig_str = f"{'-':<10} {'N/A':<15}"
        
        # PCA features data (train and test)
        if i < len(pca_train_corr):
            pca_idx, train_corr = pca_train_corr[i]
            pca_train_str = f"PC{pca_idx+1:<6} {train_corr:+.6f}"
            
            # Test correlation
            if i < len(pca_test_corr):
                _, test_corr = pca_test_corr[i]
                pca_test_str = f"{test_corr:+.6f}"
            else:
                pca_test_str = "N/A"
        else:
            pca_train_str = f"{'-':<8} {'N/A':<15}"
            pca_test_str = "N/A"
        
        print(f"{rank:<6} {orig_str:<25} {pca_train_str:<23} {pca_test_str:<15}")
    
    print(f"\nDataset sizes: Train={train_size}, Test={test_size}")

# ============================================================================
# t-SNE VISUALIZATION - ORIGINAL vs PCA FEATURES (TRAIN DATASET)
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
all_embeddings_pca = []

for idx, phase in enumerate(phases):
    print(f"\nProcessing {phase.upper()}...")
    
    # Get train data only
    train_size = train_sizes[phase]
    
    # Original features - select top N best features
    orig_correlations = original_correlations[phase]
    n_top_orig = min(N_PCA_COMPONENTS, len(orig_correlations))
    top_feature_indices = [feat_idx for feat_idx, _ in orig_correlations[:n_top_orig]]
    
    original_features = integrated_features_combined[phase][:train_size, top_feature_indices]
    
    # PCA features - select first N components
    pca_features = pca_results[phase]['reduced_features'][:train_size, :N_PCA_COMPONENTS]
    
    # Flow values for coloring
    flow_values = flow_values_combined[phase][:train_size]
    
    # Sample numbers (time index) for 4th row
    sample_numbers = np.arange(train_size)
    
    # Apply t-SNE to original features
    print(f"  Applying t-SNE to top {n_top_orig} original features...")
    tsne_orig = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embedding_orig = tsne_orig.fit_transform(original_features)
    
    # Apply t-SNE to PCA features
    print(f"  Applying t-SNE to {pca_features.shape[1]} PCA components...")
    tsne_pca = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    embedding_pca = tsne_pca.fit_transform(pca_features)
    
    # Store embeddings with phase info for 4th row
    all_embeddings_orig.append((embedding_orig, sample_numbers, phase))
    all_embeddings_pca.append((embedding_pca, sample_numbers, phase))
    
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
    
    # Plot PCA features colored by flow (right column, rows 0-2)
    ax_pca = axes[idx, 1]
    scatter_pca = ax_pca.scatter(embedding_pca[:, 0], embedding_pca[:, 1], 
                                c=flow_values, cmap='viridis', 
                                s=30, alpha=0.7, edgecolors='k', linewidth=0.3)
    ax_pca.set_xlabel('t-SNE Component 1', fontweight='bold', fontsize=12)
    ax_pca.set_ylabel('t-SNE Component 2', fontweight='bold', fontsize=12)
    ax_pca.set_title(f'{phase.upper()} - First {pca_features.shape[1]} PCA Components', 
                    fontsize=13, fontweight='bold', pad=10)
    ax_pca.grid(True, alpha=0.3, linestyle='--')
    cbar_pca = plt.colorbar(scatter_pca, ax=ax_pca, fraction=0.046, pad=0.04)
    cbar_pca.set_label('Flow Value', fontweight='bold', fontsize=10)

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

# Right plot (4th row): PCA features colored by time
ax_time_pca = axes[3, 1]
for embedding_pca, sample_numbers, phase in all_embeddings_pca:
    scatter_time = ax_time_pca.scatter(embedding_pca[:, 0], embedding_pca[:, 1], 
                                      c=sample_numbers, cmap='plasma', 
                                      s=30, alpha=0.7, edgecolors='k', linewidth=0.3,
                                      label=phase.upper())
ax_time_pca.set_xlabel('t-SNE Component 1', fontweight='bold', fontsize=12)
ax_time_pca.set_ylabel('t-SNE Component 2', fontweight='bold', fontsize=12)
ax_time_pca.set_title('Combined Phases - PCA Features (Colored by Sample Number)', 
                     fontsize=13, fontweight='bold', pad=10)
ax_time_pca.grid(True, alpha=0.3, linestyle='--')
ax_time_pca.legend(loc='upper right', fontsize=10, framealpha=0.9)
cbar_time = plt.colorbar(scatter_time, ax=ax_time_pca, fraction=0.046, pad=0.04)
cbar_time.set_label('Sample Number (Time)', fontweight='bold', fontsize=10)

# Adjust spacing to prevent overlaps
plt.tight_layout(rect=[0, 0, 1, 0.96])

fig.suptitle('t-SNE Projections - Original vs PCA Features (Training Dataset)', 
             fontsize=16, fontweight='bold', y=0.985)

if SAVE_FIGURE == True:
    # Save in the same directory as this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_file = os.path.join(script_dir, 'tsne_original_vs_pca_GLR_train.png')
    plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"\nSaved: {output_file}")
    plt.close(fig)
else:
    plt.show()
print("\n" + "="*70)
print("\nDone!")
