"""
Flowmeter Measurement Intervals Analysis

This script analyzes the time intervals between consecutive flowmeter measurements
to identify patterns, outliers, and statistical characteristics. It produces 
histograms comparing train, test, and whole dataset intervals.

Output: flowmeter_measurement_intervals_histograms.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt


# Import common utilities
from flowanalyzer.data.configs import EmatSensorFilesConfig
from sandbox.dataset_evaluation.ops.data import load_embeddings
from sandbox.evaluation_andrey.utils_common import (load_embeddings_fa, 
                                                    calculate_statistics, plot_histogram_with_stats, 
                                                    print_section_header)

LOAD_DATASET = False  # Set to True to load composed dataset; False to load data interval 
DATA_FOLDER = './data/benchmark_datasets/benchmark_july25'
SAVE_FIGURE = False  # Set to True to save the comparison figure

# Define sensor, separator IDs and interval for which data should be loaded
sensor_id = "rofm-n01-0006"
experiment_id = "LCU_Foster_Separator_801"
sensor_data_path = os.getenv("OUTPUT_DATA_LOCATION")
start_time_train = "2025-09-03 00:00:00"
stop_time_train = "2025-09-04 00:00:00"
start_time_test = "2025-09-04 00:00:00"
stop_time_test = "2025-09-05 00:00:00"



# Import flowanalyzer modules
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path



# ============================================================================
# MAIN PROCESSING
# ============================================================================

print_section_header("Flowmeter Measurement Intervals Analysis")

print_section_header("LOADING EMBEDDINGS")

# Create data storage
benchmark_storage = create_data_storage(DATA_FOLDER)

if LOAD_DATASET == True:
    # Load embeddings for both train and test
    train_timestamps, _ = load_embeddings_fa(benchmark_storage, 'train_embeddings.hdf5')
    test_timestamps, _ = load_embeddings_fa(benchmark_storage, 'test_embeddings.hdf5')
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
    train_timestamps = np.array([emb.timestamp for emb in embeddings])

    embedding_config = EmatSensorFilesConfig(
        start_time=start_time_test,
        stop_time=stop_time_test,
        filter_string="mux_config",
        file_extension=".hdf5",
    )
    embeddings = load_embeddings(embedding_storage, embedding_config)
    test_timestamps = np.array([emb.timestamp for emb in embeddings])


print_section_header("CALCULATING INTERVALS")

# Calculate intervals
train_intervals = np.diff(train_timestamps)
test_intervals = np.diff(test_timestamps)

print(f"Train intervals: {len(train_intervals)}")
print(f"Test intervals: {len(test_intervals)}")

# Statistics
print("\nTRAIN STATISTICS:")
train_stats = calculate_statistics(train_intervals)
for key, value in train_stats.items():
    print(f"  {key.capitalize()}: {value:.2f} s")

print("\nTEST STATISTICS:")
test_stats = calculate_statistics(test_intervals)
for key, value in test_stats.items():
    print(f"  {key.capitalize()}: {value:.2f} s")

# Remove outliers for cleaner visualization (beyond mean + 1 std)
outlier_threshold_train = train_stats['mean'] + train_stats['std']
outlier_threshold_test = test_stats['mean'] + test_stats['std']

train_clean_mask = train_intervals <= outlier_threshold_train
test_clean_mask = test_intervals <= outlier_threshold_test

train_intervals_clean = train_intervals[train_clean_mask]
test_intervals_clean = test_intervals[test_clean_mask]

print(f"\nOutliers removed: Train={np.sum(~train_clean_mask)}, Test={np.sum(~test_clean_mask)}")

print_section_header("CREATING PLOTS")

# Combine train and test for whole set
all_intervals_clean = np.concatenate([train_intervals_clean, test_intervals_clean])

# Create figure with 3 histograms
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

plot_histogram_with_stats(axes[0], train_intervals_clean, 'blue', 'Train', 'Train')
plot_histogram_with_stats(axes[1], test_intervals_clean, 'red', 'Test', 'Test')
plot_histogram_with_stats(axes[2], all_intervals_clean, 'green', 'Whole Set', 'Whole')

# Overall title
fig.suptitle('Flowmeter Measurement Intervals - Histograms', fontsize=16, fontweight='bold')

plt.tight_layout()


if SAVE_FIGURE:
    # Save
    output_file = 'flowmeter_measurement_intervals_histograms.png'
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_file}")
else:   
    plt.show()

print("\nDone!")
