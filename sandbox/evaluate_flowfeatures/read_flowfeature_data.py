
import os
import numpy as np
import matplotlib.pyplot as plt
from flowanalyzer.datastorage.datastoragefactory import create_data_storage, get_joined_path
from flowanalyzer.data.flow.flowdata import load_flowregime_data_from_storage

if __name__ == "__main__":
    # Example usage
    job_name = "62_job_flowfeature_inference"
        
    sensor_id = "rofm-n01-0006" # Sensor ID, e.g., 'rofm_n01-0006'
    separator_id = "LCU_Foster_Separator_801" # Experiment ID, e.g., 'LCU_Foster_Separator_801'
    metric = 'liquid_coverage' # Can either be 'flow_stability', 'liquid_coverage', 'roll_min_of_ds', 'roll_max_of_ds', 'roll_mean_of_ds', or 'roll_std_of_ds'
    regime = 'slug_regime' # Can either be 'slug_regime', 'slowslug_regime' or 'trend'

    output_base_path = os.getenv("OUTPUT_DATA_LOCATION")
    output_base_path = "az://results"
    output_storage = create_data_storage(get_joined_path(output_base_path, [sensor_id, separator_id, job_name, metric, regime]))

    df = load_flowregime_data_from_storage(metric=metric, regime=regime, output_storage=output_storage)
    numpy_times = df['timestamps'].to_numpy()
    numpy_data = np.stack(df["amplitudes"].to_numpy())


    dt = np.median(np.diff(numpy_times))
    if dt < 1:
        downsample_factor = int(1 / dt)  # Downsample to 10-second intervals
        numpy_times = numpy_times[::downsample_factor]
        numpy_data = numpy_data[::downsample_factor]


    plt.figure()
    plt.plot(numpy_times.astype('datetime64[s]'), numpy_data)
    plt.xlabel('Time')
    plt.ylabel(f"{metric} [a.u.]")
    plt.grid(True)
    plt.legend()
    plt.show()
