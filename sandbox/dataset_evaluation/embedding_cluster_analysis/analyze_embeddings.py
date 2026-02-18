"""
Script to analyze embedding data from September 2025 (2025-09-01 to 2025-10-01)
with temperature detrending and flow status change detection
"""

import os
import sys
from pathlib import Path
import numpy as np
from datetime import datetime

from flowanalyzer.data.configs import LoadReferencesConfig
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from sandbox.dataset_evaluation.embedding_cluster_analysis.utils.analysis import (
    analyze_embeddings,
    extract_temperature_effect,
    remove_temperature_from_embeddings,
    detect_flow_status_changes,
    detect_pattern_changes,
    segment_analysis,
    cluster_similar_segments,
    plot_embedding_analysis,
    plot_temperature_analysis,
    plot_flow_status_detection,
    plot_pattern_change_analysis,
    print_statistics,
    print_flow_status_summary,
    print_segment_clustering_summary,
)
from sandbox.dataset_evaluation.embedding_cluster_analysis.utils.data import load_dataset

if __name__ == "__main__":


    sensor_id = "rofm-n01-0006"
    experiment_id = "LCU_Foster_Separator_801"  # "LCU_Foster_2_28H"
    separator_id = "LCU_Foster_Separator_801"

    input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")

    start_time = "2025-10-01 00:00:00"
    stop_time = "2025-10-05 00:00:00"

    data_path = get_joined_path(reference_output_base_path, [separator_id])
    reference_storage = create_data_storage(data_path)
    reference_config = LoadReferencesConfig(
        filter_str="Foster",
    )

    data_path = get_joined_path(input_base_path, [sensor_id, experiment_id])
    embedding_storage = create_data_storage(data_path)

    # Format timestamps for filenames: YYYYMMDD_HHMMSS (no colons for Windows compatibility)
    start_dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S")
    stop_dt = datetime.strptime(stop_time, "%Y-%m-%d %H:%M:%S")
    start_time_formatted = start_dt.strftime("%Y%m%d_%H%M%S")
    stop_time_formatted = stop_dt.strftime("%Y%m%d_%H%M%S")
    

    embeddings, reference_data = load_dataset(
        reference_storage=reference_storage,
        reference_config=reference_config,
        embedding_storage=embedding_storage,
        start_time=start_time,
        stop_time=stop_time,
        filter_string="mux_config",
        file_extension=".hdf5",
        use_full_embeddings=False,
    )

    embedding_array = (
        np.squeeze(np.array([emb.embedding_data for emb in embeddings])).reshape(
            (len(embeddings), -1)
        )
    )
    timestamps = np.array([emb.timestamp for emb in embeddings])
        
    print("Embedding array shape: %s", embedding_array.shape)
    print("Embedding timestamps shape: %s", timestamps.shape)

    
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
    plot_embedding_analysis(embedding_array, timestamps, datetime_stamps, stats)
    plot_temperature_analysis(embedding_array, datetime_stamps, trend, residuals, 
                            pc1, embedding_detrended)
    plot_flow_status_detection(clusters, embedding_2d)
    plot_pattern_change_analysis(embedding_array, embedding_detrended, datetime_stamps, pattern_analysis, 
                                segments, segment_colors)
    
    # Print summaries
    print_flow_status_summary(clusters, change_datetimes, change_indices, timestamps)
    print_segment_clustering_summary(segments, segment_clusters)
