"""
Separator Measurement Intervals Analysis

This script analyzes the time intervals between consecutive separator measurements
for all flow phases (gas, oil, water). It creates visualizations comparing intervals
with and without outliers for train, test, and combined datasets.

Output: separator_measurement_intervals_*.png (3 files)
"""

from datetime import datetime
import os
import numpy as np
import matplotlib.pyplot as plt

from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.data.configs import LoadReferencesConfig
from sandbox.dataset_evaluation.ops.data import load_reference_data


# Import common utilities
from sandbox.evaluation_andrey.utils_common import ( load_reference_timestamps_from_dataset, 
                                                    plot_phase_histogram, 
                                                    print_section_header)

SAVE_FIGURE = False  # Set to True to save the comparison figure
LOAD_DATASET = False  # Set to True to load composed dataset; False to load data interval 
DATA_FOLDER = './data/benchmark_datasets/benchmark_july25'



# Define sensor, separator IDs and interval for which data should be loaded
sensor_id = "rofm-n01-0006"
separator_id = "LCU_Foster_Separator_801"
reference_id = "LCU_Foster_Separator_801"
input_base_path = os.getenv("OUTPUT_DATA_LOCATION")
reference_output_base_path = os.getenv("REFERENCE_OUTPUT_DATA_LOCATION")
start_time_train = "2025-09-01 00:00:00"
stop_time_train = "2025-09-23 00:00:00"
start_time_test = "2025-09-23 00:00:00"
stop_time_test = "2025-09-30 00:00:00"


# ============================================================================
# MAIN PROCESSING
# ============================================================================

print_section_header("Separator Measurement Intervals Analysis")

print_section_header("LOADING REFERENCE DATA")


if LOAD_DATASET == True:
    # Create data storage
    benchmark_storage = create_data_storage(DATA_FOLDER)
    # Load reference data for both train and test
    train_timestamps = load_reference_timestamps_from_dataset(benchmark_storage, 
                                                      'train_reference_data.hdf5')
    test_timestamps = load_reference_timestamps_from_dataset(benchmark_storage, 
                                                     'test_reference_data.hdf5')
else:
        
    data_path = get_joined_path(reference_output_base_path , [reference_id])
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
    train_timestamps = {phase: np.array([ref.timestamp for ref in phase_data]) 
                        for phase,phase_data in reference_data.items()}
    reference_data = load_reference_data(
        reference_storage=reference_storage,
        config=reference_config,
        start_time=start_time_test,
        stop_time=stop_time_test,
    )
    test_timestamps = {phase: np.array([ref.timestamp for ref in phase_data]) 
                                       for phase,phase_data in reference_data.items()} 


print_section_header("CALCULATING INTERVALS")

phases = ['gas', 'oil', 'water']

# Calculate intervals for each phase
train_intervals = {}
test_intervals = {}
whole_intervals = {}

for phase in phases:
    train_intervals[phase] = np.diff(train_timestamps[phase])
    test_intervals[phase] = np.diff(test_timestamps[phase])
    
    # Combine for whole set
    whole_timestamps = np.concatenate([train_timestamps[phase], test_timestamps[phase]])
    whole_timestamps.sort()
    whole_intervals[phase] = np.diff(whole_timestamps)
    
    print(f"\n{phase.upper()}:")
    print(f"  Train intervals: {len(train_intervals[phase])}")
    print(f"  Test intervals:  {len(test_intervals[phase])}")
    print(f"  Whole intervals: {len(whole_intervals[phase])}")

print_section_header("CREATING PLOTS")

# Create 3 figures (Train, Test, Whole Set)
datasets = {
    'Train': train_intervals,
    'Test': test_intervals,
    'Whole Set': whole_intervals
}

colors = {'gas': 'red', 'oil': 'green', 'water': 'blue', 'all': 'purple'}

for dataset_name, dataset_intervals in datasets.items():
    # Create figure with 2 rows x 4 columns (8 subplots)
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    
    # Process individual phases + combined
    plot_configs = [
        ('gas', 0, 'Gas'),
        ('oil', 1, 'Oil'),
        ('water', 2, 'Water'),
        ('all', 3, 'All Flows')
    ]
    
    for phase, col_idx, phase_label in plot_configs:
        # Get data - combine all phases for 'all'
        if phase == 'all':
            data_list = [dataset_intervals[p] for p in phases if len(dataset_intervals[p]) > 0]
            data = np.concatenate(data_list) if data_list else np.array([])
        else:
            data = dataset_intervals[phase]
        
        # Top row: with outliers
        plot_phase_histogram(axes[0, col_idx], data, colors[phase],
                           f'{phase_label} - With Outliers', with_outliers=True)
        
        # Bottom row: without outliers
        plot_phase_histogram(axes[1, col_idx], data, colors[phase],
                           f'{phase_label} - Without Outliers', with_outliers=False)
    
    # Overall title
    fig.suptitle(f'Separator Measurement Intervals - {dataset_name}',
                 fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    
    # Save
    if SAVE_FIGURE:
        output_file = (f"separator_measurement_intervals_{dataset_name.lower().replace(" ", "_")}"
                        f".png")
        plt.savefig(output_file, dpi=150, bbox_inches='tight')
        print(f"Saved: {output_file}")
    else:
        plt.show()

print("\nDone!")
