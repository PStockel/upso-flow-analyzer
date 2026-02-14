"""
Script to analyze embedding data from September 2025 (2025-09-01 to 2025-10-01)
with temperature detrending and flow status change detection
"""

import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
from scipy.signal import savgol_filter, welch
from scipy.stats import ks_2samp, entropy
from sklearn.metrics import silhouette_score, davies_bouldin_score
import scipy.stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import ruptures as rpt


def analyze_embeddings(embeddings):
    """Analyze embeddings and extract key statistics"""
    
    # Extract arrays
    embedding_array = np.array([emb.embedding_data.flatten() for emb in embeddings])
    timestamps = np.array([emb.timestamp for emb in embeddings])
    
    # Convert timestamps to datetime
    datetime_stamps = [datetime.fromtimestamp(ts) for ts in timestamps]
    
    # Basic statistics
    stats = {
        'total_samples': len(embeddings),
        'embedding_dimension': embedding_array.shape[1],
        'start_time': datetime_stamps[0],
        'end_time': datetime_stamps[-1],
        'duration_days': (datetime_stamps[-1] - datetime_stamps[0]).total_seconds() / 86400,
    }
    
    # Time gaps analysis
    time_diffs = np.diff(timestamps)
    stats['avg_sampling_interval_sec'] = np.mean(time_diffs)
    stats['median_sampling_interval_sec'] = np.median(time_diffs)
    stats['max_gap_sec'] = np.max(time_diffs)
    stats['min_gap_sec'] = np.min(time_diffs)
    
    # Embedding statistics
    stats['embedding_mean'] = np.mean(embedding_array, axis=0)
    stats['embedding_std'] = np.std(embedding_array, axis=0)
    stats['embedding_min'] = np.min(embedding_array, axis=0)
    stats['embedding_max'] = np.max(embedding_array, axis=0)
    
    # Overall statistics
    stats['overall_mean'] = np.mean(embedding_array)
    stats['overall_std'] = np.std(embedding_array)
    stats['overall_min'] = np.min(embedding_array)
    stats['overall_max'] = np.max(embedding_array)
    
    # Check for NaN or inf
    stats['has_nan'] = np.any(np.isnan(embedding_array))
    stats['has_inf'] = np.any(np.isinf(embedding_array))
    
    return stats, embedding_array, timestamps, datetime_stamps


def extract_temperature_effect(embedding_array, timestamps, window_hours=6):
    """
    Extract periodic/temperature-like effects from embeddings.
    Uses smoothing to identify slow-varying trends that may be temperature-related.
    """
    # Compute PCA to reduce dimensionality
    scaler = StandardScaler()
    embedding_scaled = scaler.fit_transform(embedding_array)
    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(embedding_scaled).flatten()

    # Derive smoothing window from median sampling interval
    time_diffs = np.diff(timestamps)
    median_dt = np.median(time_diffs) if len(time_diffs) > 0 else 0.0
    if not np.isfinite(median_dt) or median_dt <= 0:
        median_dt = 10.0
    window_size = int((window_hours * 3600) / median_dt)
    if window_size % 2 == 0:
        window_size += 1
    window_size = max(51, window_size)
    window_size = min(window_size, max(51, len(pc1) - 1))

    try:
        trend = savgol_filter(pc1, window_length=window_size, polyorder=3)
    except ValueError:
        trend = pc1  # Fallback if window is too large or window parameters are invalid

    # Compute residuals (detrended signal)
    residuals = pc1 - trend

    return trend, residuals, pc1, pca, scaler


def remove_temperature_from_embeddings(embedding_array, trend):
    """
    Remove temperature/periodic effect from embeddings by regressing it out.
    """
    # Standardize trend
    trend_normalized = (trend - np.mean(trend)) / (np.std(trend) + 1e-8)
    
    # For each dimension, regress out the trend
    embedding_detrended = embedding_array.copy()
    for i in range(embedding_array.shape[1]):
        dim_data = embedding_array[:, i]
        # Linear regression to find coefficient
        coeff = np.polyfit(trend_normalized, dim_data, 1)[0]
        # Remove the trend component
        embedding_detrended[:, i] = dim_data - coeff * trend_normalized
    
    return embedding_detrended


def detect_flow_status_changes(embedding_array_detrended, timestamps, n_clusters=None):
    """
    Detect flow status changes using clustering on detrended embeddings.
    If n_clusters is None, automatically determine optimal number of clusters.
    """
    # Use PCA to reduce to 2D for easier visualization
    scaler = StandardScaler()
    embedding_scaled = scaler.fit_transform(embedding_array_detrended)
    pca = PCA(n_components=2)
    embedding_2d = pca.fit_transform(embedding_scaled)
    
    # Automatically determine optimal clusters if not specified
    if n_clusters is None:
        n_clusters, silhouette_scores = find_optimal_clusters(embedding_2d, max_clusters=10)
        print(f"Optimal number of clusters determined: {n_clusters}")
    
    # Perform KMeans clustering to identify flow states
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embedding_2d)
    
    # Find change points (where cluster assignment changes)
    cluster_changes = np.diff(clusters)
    change_indices = np.where(cluster_changes != 0)[0] + 1
    change_times = timestamps[change_indices]
    change_datetimes = [datetime.fromtimestamp(t) for t in change_times]
    
    return clusters, embedding_2d, pca, scaler, change_indices, change_datetimes, kmeans


def find_optimal_clusters(embedding_2d, max_clusters=10):
    """
    Find optimal number of clusters using silhouette score and elbow method.
    Returns optimal number of clusters and scores for all tested values.
    """
    silhouette_scores = []
    db_scores = []
    inertias = []
    K_range = range(2, max_clusters + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(embedding_2d)
        
        # Silhouette score (higher is better, range -1 to 1)
        silhouette = silhouette_score(embedding_2d, clusters)
        silhouette_scores.append(silhouette)
        
        # Davies-Bouldin index (lower is better)
        db = davies_bouldin_score(embedding_2d, clusters)
        db_scores.append(db)
        
        # Inertia (for elbow method)
        inertias.append(kmeans.inertia_)
    
    # Find optimal k based on silhouette score
    optimal_k = K_range[np.argmax(silhouette_scores)]
    
    print(f"\nCluster Optimization Results:")
    print(f"  Silhouette scores: {[f'{s:.3f}' for s in silhouette_scores]}")
    print(f"  Davies-Bouldin scores: {[f'{s:.3f}' for s in db_scores]}")
    print(f"  Optimal clusters (by silhouette): {optimal_k} (score: {max(silhouette_scores):.3f})")
    
    return optimal_k, {
        'silhouette': list(zip(K_range, silhouette_scores)),
        'davies_bouldin': list(zip(K_range, db_scores)),
        'inertia': list(zip(K_range, inertias))
    }


def plot_temperature_analysis(embedding_array, datetime_stamps, trend, residuals, 
                             pc1, embedding_detrended, output_dir):
    """Generate plots for temperature analysis and detrending"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    fig, axes = plt.subplots(3, 2, figsize=(16, 12))
    
    # Original PC1 with trend
    axes[0, 0].plot(datetime_stamps, pc1, 'b-', alpha=0.5, linewidth=0.8, label='Original PC1')
    axes[0, 0].plot(datetime_stamps, trend, 'r-', linewidth=2, label='Extracted Trend (Temperature)')
    axes[0, 0].set_ylabel('PC1 Value')
    axes[0, 0].set_title('PC1 with Extracted Temperature-like Trend')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Residuals (detrended)
    axes[0, 1].plot(datetime_stamps, residuals, 'g-', alpha=0.7, linewidth=0.5)
    axes[0, 1].set_ylabel('Residual Value')
    axes[0, 1].set_title('Detrended Signal (after removing temperature effect)')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # Trend over time (normalized)
    trend_norm = (trend - np.mean(trend)) / (np.std(trend) + 1e-8)
    axes[1, 0].plot(datetime_stamps, trend_norm, 'r-', linewidth=1.5)
    axes[1, 0].set_ylabel('Normalized Trend')
    axes[1, 0].set_title('Normalized Temperature Trend Over Time')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Distribution of original vs detrended embedding means
    embedding_means_orig = np.mean(embedding_array, axis=1)
    embedding_means_detrended = np.mean(embedding_detrended, axis=1)
    
    axes[1, 1].hist(embedding_means_orig, bins=50, alpha=0.5, label='Original', color='blue', edgecolor='black')
    axes[1, 1].hist(embedding_means_detrended, bins=50, alpha=0.5, label='Detrended', color='green', edgecolor='black')
    axes[1, 1].set_xlabel('Mean Embedding Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution: Original vs Detrended')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Time series comparison
    window = 100  # Moving average window
    embedding_means_orig_ma = pd.Series(embedding_means_orig).rolling(window).mean()
    embedding_means_detrended_ma = pd.Series(embedding_means_detrended).rolling(window).mean()
    
    axes[2, 0].plot(datetime_stamps, embedding_means_orig_ma, 'b-', linewidth=1.5, label='Original (MA)')
    axes[2, 0].plot(datetime_stamps, embedding_means_detrended_ma, 'g-', linewidth=1.5, label='Detrended (MA)')
    axes[2, 0].set_ylabel('Mean Embedding Value')
    axes[2, 0].set_title(f'Embedding Mean with {window}-sample Moving Average')
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()
    
    # Variance comparison
    window_var = 100
    var_orig = pd.Series(np.var(embedding_array, axis=1)).rolling(window_var).mean()
    var_detrended = pd.Series(np.var(embedding_detrended, axis=1)).rolling(window_var).mean()
    
    axes[2, 1].plot(datetime_stamps, var_orig, 'b-', linewidth=1.5, label='Original')
    axes[2, 1].plot(datetime_stamps, var_detrended, 'g-', linewidth=1.5, label='Detrended')
    axes[2, 1].set_ylabel('Variance')
    axes[2, 1].set_xlabel('Time')
    axes[2, 1].set_title(f'Embedding Variance with {window_var}-sample Moving Average')
    axes[2, 1].grid(True, alpha=0.3)
    axes[2, 1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_temperature_detrending.png'), dpi=150)
    plt.close()
    
    print(f"Temperature analysis plots saved")


def plot_flow_status_detection(clusters, embedding_2d, output_dir):
    """Generate plots for flow status change detection"""
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Scatter plot of 2D embeddings colored by cluster with fixed scale
    n_clusters = len(np.unique(clusters))
    scatter = axes[0].scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=clusters, 
                                cmap='viridis', s=20, alpha=0.6, edgecolors='none',
                                vmin=0, vmax=n_clusters-1)
    
    # Add cluster labels and centers
    unique_clusters = np.unique(clusters)
    for cluster_id in unique_clusters:
        cluster_mask = clusters == cluster_id
        cluster_center = embedding_2d[cluster_mask].mean(axis=0)
        axes[0].text(cluster_center[0], cluster_center[1], str(int(cluster_id)), 
                       fontsize=14, fontweight='bold', ha='center', va='center',
                       bbox=dict(boxstyle='circle', facecolor='white', alpha=0.8, edgecolor='black', linewidth=2))
    
    axes[0].set_xlabel('PC1')
    axes[0].set_ylabel('PC2')
    axes[0].set_title('Flow Status Clustering (2D PCA of Detrended Embeddings)')
    cbar = plt.colorbar(scatter, ax=axes[0], label='Cluster')
    cbar.set_ticks(unique_clusters)
    axes[0].grid(True, alpha=0.3)
    
    # Cluster distribution
    unique_clusters_dist, counts = np.unique(clusters, return_counts=True)
    axes[1].bar(unique_clusters_dist, counts, alpha=0.7, color='teal', edgecolor='black')
    axes[1].set_xlabel('Cluster (Flow Status)')
    axes[1].set_ylabel('Number of Samples')
    axes[1].set_title('Distribution of Flow Status')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_flow_status_detection.png'), dpi=150)
    plt.close()
    
    print(f"Flow status detection plots saved")


def print_flow_status_summary(clusters, change_datetimes, change_indices, timestamps):
    """Print summary of detected flow status changes"""
    print("\n" + "="*70)
    print("FLOW STATUS CHANGE DETECTION")
    print("="*70)
    
    unique_clusters, counts = np.unique(clusters, return_counts=True)
    print(f"\nDetected {len(unique_clusters)} flow statuses:")
    for cluster, count in zip(unique_clusters, counts):
        pct = 100 * count / len(clusters)
        print(f"  Status {cluster}: {count:,} samples ({pct:.1f}%)")
    
    print(f"\nTotal status changes detected: {len(change_datetimes)}")
    if len(change_datetimes) > 0:
        print("\nFirst 10 flow status changes:")
        for i, change_time in enumerate(change_datetimes[:10]):
            print(f"  {i+1}. {change_time}")
    
    # Duration analysis
    if len(change_indices) > 0:
        change_durations = np.diff(np.concatenate([[0], change_indices, [len(clusters)]]))
        change_duration_hours = change_durations * np.median(np.diff(timestamps)) / 3600
        
        print(f"\nDuration statistics for flow status periods:")
        print(f"  Mean duration: {np.mean(change_duration_hours):.2f} hours")
        print(f"  Median duration: {np.median(change_duration_hours):.2f} hours")
        print(f"  Min duration: {np.min(change_duration_hours):.2f} hours")
        print(f"  Max duration: {np.max(change_duration_hours):.2f} hours")
    
    print("\n" + "="*70)


def detect_pattern_changes(embedding_array, timestamps, datetime_stamps, window_size=500):
    """
    Detect significant pattern changes using multiple methods:
    1. Change point detection (PELT algorithm)
    2. Statistical divergence between consecutive windows
    3. Spectral analysis changes
    """
    
    # Compute PCA scores for univariate analysis
    scaler = StandardScaler()
    embedding_scaled = scaler.fit_transform(embedding_array)
    pca = PCA(n_components=1)
    signal = pca.fit_transform(embedding_scaled).flatten()
    
    # Method 1: Binary Segmentation for change points
    algo = rpt.Pelt(model="l2", min_size=50, jump=10).fit(signal.reshape(-1, 1))
    changepoints = algo.predict(pen=10)
    
    # Method 2: Statistical divergence (KS test between consecutive windows)
    divergence_scores = []
    divergence_indices = []
    for i in range(len(signal) - window_size):
        window1 = signal[i:i+window_size//2]
        window2 = signal[i+window_size//2:i+window_size]
        ks_stat, p_value = ks_2samp(window1, window2)
        divergence_scores.append(ks_stat)
        divergence_indices.append(i + window_size//2)
    
    divergence_scores = np.array(divergence_scores)
    divergence_indices = np.array(divergence_indices)
    
    # Find peaks in divergence scores (potential change points)
    threshold = np.percentile(divergence_scores, 75)
    peak_indices = np.where(divergence_scores > threshold)[0]
    potential_changes = divergence_indices[peak_indices]
    
    # Method 3: Spectral analysis changes
    # Compute spectral entropy in sliding windows
    spectral_entropy_scores = []
    spectral_entropy_indices = []
    
    for i in range(0, len(signal) - window_size, window_size//4):
        window = signal[i:i+window_size]
        # Compute power spectral density
        freqs, psd = welch(window, fs=1.0, nperseg=min(256, len(window)))
        # Normalize PSD
        psd_norm = psd / np.sum(psd)
        # Compute entropy
        ent = entropy(psd_norm + 1e-10)
        spectral_entropy_scores.append(ent)
        spectral_entropy_indices.append(i + window_size//2)
    
    spectral_entropy_scores = np.array(spectral_entropy_scores)
    spectral_entropy_indices = np.array(spectral_entropy_indices)
    
    return {
        'signal': signal,
        'changepoints_pelt': changepoints,
        'divergence_scores': divergence_scores,
        'divergence_indices': divergence_indices,
        'divergence_threshold': threshold,
        'potential_changes': potential_changes,
        'spectral_entropy_scores': spectral_entropy_scores,
        'spectral_entropy_indices': spectral_entropy_indices,
    }


def segment_analysis(embedding_array, timestamps, datetime_stamps, changepoints):
    """
    Analyze characteristics of each segment between changepoints
    """
    
    segments = []
    changepoints = [0] + list(changepoints) + [len(embedding_array)]
    changepoints = sorted(list(set(changepoints)))
    
    for i in range(len(changepoints) - 1):
        start_idx = changepoints[i]
        end_idx = changepoints[i + 1]
        
        segment_data = embedding_array[start_idx:end_idx]
        segment_times = timestamps[start_idx:end_idx]
        segment_datetimes = datetime_stamps[start_idx:end_idx]
        
        # Flatten segment data for statistics
        segment_flat = segment_data.flatten()
        
        # Compute segment statistics
        segment_info = {
            'start_idx': start_idx,
            'end_idx': end_idx,
            'duration': end_idx - start_idx,
            'start_time': segment_datetimes[0],
            'end_time': segment_datetimes[-1],
            'mean_value': np.mean(segment_data),
            'std_value': np.std(segment_data),
            'min_value': np.min(segment_data),
            'max_value': np.max(segment_data),
            'range': np.max(segment_data) - np.min(segment_data),
            'kurtosis': float(scipy.stats.kurtosis(segment_flat)),
            'skewness': float(scipy.stats.skew(segment_flat)),
        }
        
        # Spectral characteristics
        scaler = StandardScaler()
        segment_scaled = scaler.fit_transform(segment_data)
        pca = PCA(n_components=1)
        signal = pca.fit_transform(segment_scaled).flatten()
        
        freqs, psd = welch(signal, fs=1.0, nperseg=min(256, len(signal)))
        segment_info['spectral_entropy'] = entropy((psd / np.sum(psd)) + 1e-10)
        
        segments.append(segment_info)
    
    return segments


def plot_pattern_change_analysis(embedding_array, embedding_array_detrended, datetime_stamps, pattern_analysis, 
                                segments, segment_colors, output_dir):
    """Generate plots for pattern change analysis with color-coded similar segments"""
    
    signal = pattern_analysis['signal']
    changepoints = pattern_analysis['changepoints_pelt']
    divergence_scores = pattern_analysis['divergence_scores']
    divergence_indices = np.array(pattern_analysis['divergence_indices'], dtype=int)
    potential_changes = np.array(pattern_analysis['potential_changes'], dtype=int)
    spectral_entropy_scores = pattern_analysis['spectral_entropy_scores']
    spectral_entropy_indices = np.array(pattern_analysis['spectral_entropy_indices'], dtype=int)
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    
    # Plot 1: Original mean vs De-tempered mean with changepoints (color-coded by segment)
    embedding_means_detrended = np.mean(embedding_array_detrended, axis=1)
    embedding_means_original = np.mean(embedding_array, axis=1)
    segment_starts = [seg['start_idx'] for seg in segments]
    
    # Plot original mean as light background
    axes[0].plot(datetime_stamps, embedding_means_original, 'gray', linewidth=1, 
                alpha=0.3, label='Original Mean', linestyle='--')
    
    # Plot de-tempered mean color-coded by segment
    for i, seg in enumerate(segments):
        start_idx = seg['start_idx']
        end_idx = seg['end_idx']
        if end_idx <= len(datetime_stamps):
            axes[0].plot(datetime_stamps[start_idx:end_idx], embedding_means_detrended[start_idx:end_idx], 
                        color=segment_colors[i], linewidth=1.5, alpha=0.9, label='De-tempered Mean' if i == 0 else '')
    
    axes[0].set_ylabel('Mean Value')
    axes[0].set_title('Original vs De-tempered Mean with Segments (color = similar segments)')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    # Plot 2: KS divergence scores
    # Ensure indices are within bounds
    valid_mask = divergence_indices < len(datetime_stamps)
    valid_indices = divergence_indices[valid_mask]
    valid_scores = divergence_scores[valid_mask]
    
    axes[1].plot([datetime_stamps[int(idx)] for idx in valid_indices], valid_scores, 
                'g-', linewidth=0.5, alpha=0.7)
    axes[1].axhline(pattern_analysis['divergence_threshold'], color='r', linestyle='--', 
                   label=f'Threshold ({pattern_analysis["divergence_threshold"]:.3f})')
    
    # Plot potential changes
    potential_changes_valid = potential_changes[potential_changes < len(datetime_stamps)]
    if len(potential_changes_valid) > 0:
        potential_changes_datetimes = [datetime_stamps[int(idx)] for idx in potential_changes_valid]
        potential_changes_scores = [divergence_scores[np.argmin(np.abs(divergence_indices - idx))] 
                                   for idx in potential_changes_valid]
        axes[1].scatter(potential_changes_datetimes, potential_changes_scores,
                       color='r', s=10, marker='^', label='Detected Changes', zorder=5)
    
    axes[1].set_ylabel('KS Statistic')
    axes[1].set_title('Statistical Divergence (KS test between consecutive windows)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    # Plot 3: Spectral entropy (color-coded by segment)
    for i, seg in enumerate(segments):
        start_idx = seg['start_idx']
        end_idx = seg['end_idx']
        mask = (spectral_entropy_indices >= start_idx) & (spectral_entropy_indices < end_idx)
        if np.any(mask):
            indices_in_seg = spectral_entropy_indices[mask]
            scores_in_seg = spectral_entropy_scores[mask]
            axes[2].plot([datetime_stamps[int(idx)] for idx in indices_in_seg], scores_in_seg, 
                        color=segment_colors[i], linewidth=2, alpha=0.8, marker='o', markersize=4)
    
    axes[2].set_ylabel('Spectral Entropy')
    axes[2].set_xlabel('Time')
    axes[2].set_title('Spectral Entropy Over Time (color = similar segments)')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '07_pattern_change_analysis.png'), dpi=150)
    plt.close()
    
    print("Pattern change analysis plots saved")


def cluster_similar_segments(segments, n_clusters=3):
    """
    Cluster segments by their characteristics (mean, std, spectral entropy, etc.)
    Similar segments get the same cluster assignment.
    """
    
    # Extract feature vectors from segments
    features = []
    for seg in segments:
        feature_vector = [
            seg['mean_value'],
            seg['std_value'],
            seg['range'],
            seg['skewness'],
            seg['kurtosis'],
            seg['spectral_entropy'],
        ]
        features.append(feature_vector)
    
    features = np.array(features)
    
    # Standardize features
    scaler_seg = StandardScaler()
    features_scaled = scaler_seg.fit_transform(features)
    
    # Cluster segments
    kmeans_seg = KMeans(n_clusters=min(n_clusters, len(segments)), random_state=42, n_init=10)
    segment_clusters = kmeans_seg.fit_predict(features_scaled)
    
    # Assign colors to clusters using viridis colormap (consistent with flow status plot)
    unique_clusters = np.unique(segment_clusters)
    n_unique = len(unique_clusters)
    # Use same normalization as flow status detection: 0 to n_clusters-1
    colors = plt.cm.viridis(np.linspace(0, 1, n_unique))
    segment_colors = colors[segment_clusters]
    
    return segment_clusters, segment_colors, colors


def print_segment_clustering_summary(segments, segment_clusters):
    """Print summary of segment clustering"""
    
    unique_clusters = np.unique(segment_clusters)
    
    print("\nSEGMENT CLUSTERING BY SIMILARITY:")
    print("="*70)
    
    for cluster_id in unique_clusters:
        cluster_mask = segment_clusters == cluster_id
        cluster_segments = [seg for i, seg in enumerate(segments) if cluster_mask[i]]
        
        print(f"\nCluster {cluster_id + 1}: {len(cluster_segments)} segments")
        print("  Characteristics:")
        
        # Average characteristics for this cluster
        avg_mean = np.mean([seg['mean_value'] for seg in cluster_segments])
        avg_std = np.mean([seg['std_value'] for seg in cluster_segments])
        avg_entropy = np.mean([seg['spectral_entropy'] for seg in cluster_segments])
        avg_duration = np.mean([seg['duration'] for seg in cluster_segments])
        
        print(f"    Avg Mean Value: {avg_mean:.4f}")
        print(f"    Avg Std: {avg_std:.4f}")
        print(f"    Avg Spectral Entropy: {avg_entropy:.4f}")
        print(f"    Avg Duration: {avg_duration:.0f} samples")
        
        print("  Time ranges:")
        for i, seg in enumerate(cluster_segments):
            print(f"    {i+1}. {seg['start_time']} to {seg['end_time']}")
    
    print("\n" + "="*70)


def plot_embedding_analysis(embedding_array, timestamps, datetime_stamps, stats, output_dir):
    """Generate comprehensive plots for embedding analysis"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Set style
    plt.style.use('default')
    
    # 1. Time series of embedding means
    fig, axes = plt.subplots(3, 1, figsize=(15, 10))
    
    # Plot mean, std, and range over time
    embedding_means = np.mean(embedding_array, axis=1)
    embedding_stds = np.std(embedding_array, axis=1)
    
    axes[0].plot(datetime_stamps, embedding_means, 'b-', alpha=0.7, linewidth=0.5)
    axes[0].set_ylabel('Mean Embedding Value')
    axes[0].set_title('Embedding Statistics Over Time (Sep 2025)')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(datetime_stamps, embedding_stds, 'r-', alpha=0.7, linewidth=0.5)
    axes[1].set_ylabel('Std Embedding Value')
    axes[1].grid(True, alpha=0.3)
    
    # Plot range (max - min)
    embedding_ranges = np.max(embedding_array, axis=1) - np.min(embedding_array, axis=1)
    axes[2].plot(datetime_stamps, embedding_ranges, 'g-', alpha=0.7, linewidth=0.5)
    axes[2].set_ylabel('Range (Max-Min)')
    axes[2].set_xlabel('Time')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_embedding_timeseries.png'), dpi=150)
    plt.close()
    
    # 2. Distribution of embedding values
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Overall distribution
    axes[0, 0].hist(embedding_array.flatten(), bins=100, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 0].set_xlabel('Embedding Value')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of All Embedding Values')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axvline(stats['overall_mean'], color='red', linestyle='--', 
                       label=f'Mean: {stats["overall_mean"]:.3f}')
    axes[0, 0].legend()
    
    # Distribution of means
    axes[0, 1].hist(embedding_means, bins=50, alpha=0.7, color='green', edgecolor='black')
    axes[0, 1].set_xlabel('Mean Embedding Value')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Embedding Means')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Distribution of stds
    axes[1, 0].hist(embedding_stds, bins=50, alpha=0.7, color='orange', edgecolor='black')
    axes[1, 0].set_xlabel('Std Embedding Value')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Embedding Stds')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Box plot of embedding dimensions
    # Sample random dimensions if too many
    n_dims = embedding_array.shape[1]
    if n_dims > 20:
        sample_dims = np.random.choice(n_dims, 20, replace=False)
        sample_dims = sorted(sample_dims)
    else:
        sample_dims = range(n_dims)
    
    axes[1, 1].boxplot([embedding_array[:, i] for i in sample_dims], 
                       labels=[f'D{i}' for i in sample_dims])
    axes[1, 1].set_xlabel('Embedding Dimension (sampled)')
    axes[1, 1].set_ylabel('Value')
    axes[1, 1].set_title('Box Plot of Embedding Dimensions')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_embedding_distributions.png'), dpi=150)
    plt.close()
    
    # 3. Per-dimension statistics
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    dim_indices = range(embedding_array.shape[1])
    
    axes[0, 0].plot(dim_indices, stats['embedding_mean'], 'b-', linewidth=2, label='Mean')
    axes[0, 0].fill_between(dim_indices, 
                            stats['embedding_mean'] - stats['embedding_std'],
                            stats['embedding_mean'] + stats['embedding_std'],
                            alpha=0.3, label='±1 Std')
    axes[0, 0].set_xlabel('Dimension Index')
    axes[0, 0].set_ylabel('Value')
    axes[0, 0].set_title('Mean ± Std per Dimension')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    axes[0, 1].plot(dim_indices, stats['embedding_std'], 'r-', linewidth=2)
    axes[0, 1].set_xlabel('Dimension Index')
    axes[0, 1].set_ylabel('Standard Deviation')
    axes[0, 1].set_title('Std per Dimension')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(dim_indices, stats['embedding_min'], 'g-', linewidth=2, label='Min')
    axes[1, 0].plot(dim_indices, stats['embedding_max'], 'orange', linewidth=2, label='Max')
    axes[1, 0].set_xlabel('Dimension Index')
    axes[1, 0].set_ylabel('Value')
    axes[1, 0].set_title('Min/Max per Dimension')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Range per dimension
    axes[1, 1].plot(dim_indices, stats['embedding_max'] - stats['embedding_min'], 
                    'purple', linewidth=2)
    axes[1, 1].set_xlabel('Dimension Index')
    axes[1, 1].set_ylabel('Range (Max-Min)')
    axes[1, 1].set_title('Range per Dimension')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '03_dimension_statistics.png'), dpi=150)
    plt.close()
    
    # 5. Heatmap of embeddings over time (subsampled)
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Subsample for visualization
    n_samples = len(embedding_array)
    if n_samples > 1000:
        sample_indices = np.linspace(0, n_samples-1, 1000, dtype=int)
    else:
        sample_indices = np.arange(n_samples)
    
    im = ax.imshow(embedding_array[sample_indices].T, aspect='auto', cmap='viridis', 
                   interpolation='nearest')
    ax.set_xlabel('Time Index (subsampled)')
    ax.set_ylabel('Embedding Dimension')
    ax.set_title('Embedding Heatmap Over Time (Sep 2025)')
    plt.colorbar(im, ax=ax, label='Embedding Value')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '04_embedding_heatmap.png'), dpi=150)
    plt.close()
    
    print(f"\nPlots saved to: {output_dir}")


def print_statistics(stats):
    """Print summary statistics"""
    print("\n" + "="*70)
    print("EMBEDDING ANALYSIS SUMMARY")
    print("="*70)
    
    print("\nTemporal Coverage:")
    print(f"  Start time: {stats['start_time']}")
    print(f"  End time: {stats['end_time']}")
    print(f"  Duration: {stats['duration_days']:.2f} days")
    print(f"  Total samples: {stats['total_samples']:,}")
    
    print("\nSampling Statistics:")
    print(f"  Average interval: {stats['avg_sampling_interval_sec']:.2f} seconds")
    print(f"  Median interval: {stats['median_sampling_interval_sec']:.2f} seconds")
    print(f"  Min gap: {stats['min_gap_sec']:.2f} seconds")
    print(f"  Max gap: {stats['max_gap_sec']:.2f} seconds ({stats['max_gap_sec']/3600:.2f} hours)")
    
    print("\nEmbedding Dimensions:")
    print(f"  Dimension: {stats['embedding_dimension']}")
    
    print("\nEmbedding Value Statistics:")
    print(f"  Overall mean: {stats['overall_mean']:.4f}")
    print(f"  Overall std: {stats['overall_std']:.4f}")
    print(f"  Overall min: {stats['overall_min']:.4f}")
    print(f"  Overall max: {stats['overall_max']:.4f}")
    
    print("\nData Quality:")
    print(f"  Contains NaN: {stats['has_nan']}")
    print(f"  Contains Inf: {stats['has_inf']}")
    
    # Identify dimensions with high/low variance
    high_std_dims = np.argsort(stats['embedding_std'])[-5:]
    low_std_dims = np.argsort(stats['embedding_std'])[:5]
    
    print("\nDimensions with highest variability (top 5):")
    for dim in high_std_dims[::-1]:
        print(f"  Dim {dim}: std={stats['embedding_std'][dim]:.4f}, "
              f"mean={stats['embedding_mean'][dim]:.4f}")
    
    print("\nDimensions with lowest variability (bottom 5):")
    for dim in low_std_dims:
        print(f"  Dim {dim}: std={stats['embedding_std'][dim]:.4f}, "
              f"mean={stats['embedding_mean'][dim]:.4f}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    # Load embeddings and timestamps from cached npz file
    # First, try to get path from environment variable or use relative path
    embedding_file = os.getenv(
        "EMBEDDING_FILE",
        os.path.join(Path(__file__).parent, "embedding_data_rofm-n01-0006_LCU_Foster_Separator_801_2025-07-01_2025-12-31.npz")
    )
    
    if not os.path.exists(embedding_file):
        print(f"ERROR: Embedding file not found at {embedding_file}")
        print(f"Set EMBEDDING_FILE environment variable to specify the path to the embedding file.")
        sys.exit(1)
    
    print(f"Loading embeddings from: {embedding_file}")
    
    # Load data
    data = np.load(embedding_file)
    embedding_array = data['embeddings']
    timestamps = data['timestamps']
    
    print(f"Loaded {len(timestamps)} embeddings with shape {embedding_array.shape}")
    
    start = int(datetime(2025, 7, 1, 0, 0, 0).timestamp())
    end = int(datetime(2025, 7, 31, 0, 0, 0).timestamp())
    
    mask = (timestamps >= start) & (timestamps <= end)
    embedding_array_filtered = embedding_array[mask]
    timestamps_filtered = timestamps[mask]
    
    if len(timestamps_filtered) == 0:
        print(f"ERROR: No embeddings found for range ({start} to {end})")
        print(f"Available timestamp range: {timestamps.min()} to {timestamps.max()}")
        print(f"Available date range: {datetime.fromtimestamp(timestamps.min())} to {datetime.fromtimestamp(timestamps.max())}")
        sys.exit(1)
    
    print(f"Filtered to {len(timestamps_filtered)} embeddings")
    print(f"Date range: {datetime.fromtimestamp(timestamps_filtered.min())} to {datetime.fromtimestamp(timestamps_filtered.max())}")
    
    # Convert to embeddings format for compatibility
    from collections import namedtuple
    Embedding = namedtuple('Embedding', ['embedding_data', 'timestamp'])
    embeddings = [Embedding(embedding_data=embedding_array_filtered[i], timestamp=timestamps_filtered[i]) 
                  for i in range(len(timestamps_filtered))]
    
    # Create output directory with explicit date range
    start_date = datetime.fromtimestamp(timestamps_filtered.min()).strftime('%Y-%m-%d')
    end_date = datetime.fromtimestamp(timestamps_filtered.max()).strftime('%Y-%m-%d')
    output_dir = Path(__file__).parent / "plots" / f"analysis_{start_date}_to_{end_date}"
    
    # Analyze embeddings
    stats, embedding_array, timestamps, datetime_stamps = analyze_embeddings(embeddings)
    
    # Print basic statistics
    print_statistics(stats)
    
    # Extract temperature-like periodic effects
    print("\n" + "="*70)
    print("ANALYZING TEMPERATURE/PERIODIC EFFECTS")
    print("="*70)
    trend, residuals, pc1, pca, scaler = extract_temperature_effect(embedding_array, timestamps)
    print(f"Extracted temperature trend from embeddings")
    print(f"Trend range: {np.min(trend):.4f} to {np.max(trend):.4f}")
    print(f"Residuals std (detrended signal): {np.std(residuals):.4f}")
    
    # Remove temperature effect from embeddings
    embedding_detrended = remove_temperature_from_embeddings(embedding_array, trend)
    print(f"Removed temperature effect from all embedding dimensions")
    
    # Detect flow status changes
    print("\n" + "="*70)
    print("DETECTING FLOW STATUS CHANGES")
    print("="*70)
    clusters, embedding_2d, pca_2d, scaler_2d, change_indices, change_datetimes, kmeans = \
        detect_flow_status_changes(embedding_detrended, timestamps)
    print(f"Detected {len(np.unique(clusters))} flow statuses")
    print(f"Found {len(change_datetimes)} flow status change points")
    
    # Detect pattern changes in marked regions
    print("\n" + "="*70)
    print("ANALYZING PATTERN CHANGES IN MARKED REGIONS")
    print("="*70)
    pattern_analysis = detect_pattern_changes(embedding_detrended, timestamps, datetime_stamps, window_size=500)
    print(f"Detected {len(pattern_analysis['changepoints_pelt'])} changepoints using PELT algorithm")
    print(f"Found {len(pattern_analysis['potential_changes'])} potential changes via statistical divergence")
    
    # Analyze characteristics of each segment
    segments = segment_analysis(embedding_detrended, timestamps, datetime_stamps, 
                              pattern_analysis['changepoints_pelt'])
    print(f"Segmented data into {len(segments)} regions")
    
    # Cluster similar segments and assign colors (using optimal cluster number from flow status detection)
    optimal_segment_clusters = len(np.unique(clusters))
    segment_clusters, segment_colors, cluster_colors = cluster_similar_segments(segments, n_clusters=optimal_segment_clusters)
    print(f"Clustered segments into {len(np.unique(segment_clusters))} similarity groups")
    
    # Generate plots
    plot_embedding_analysis(embedding_array, timestamps, datetime_stamps, stats, output_dir)
    plot_temperature_analysis(embedding_array, datetime_stamps, trend, residuals, 
                            pc1, embedding_detrended, output_dir)
    plot_flow_status_detection(clusters, embedding_2d, output_dir)
    plot_pattern_change_analysis(embedding_array, embedding_detrended, datetime_stamps, pattern_analysis, 
                                segments, segment_colors, output_dir)
    
    # Print summaries
    print_flow_status_summary(clusters, change_datetimes, change_indices, timestamps)
    print_segment_clustering_summary(segments, segment_clusters)
