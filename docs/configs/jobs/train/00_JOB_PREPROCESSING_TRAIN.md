# Job Setup Guide: EMAT Sensor Data Preprocessing

This guide explains how to configure and run the **EMAT sensor data preprocessing job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow. In this job, raw EMAT sensor data is preprocessed and normalization parameters are trained for use in subsequent jobs.

______________________________________________________________________

## 1. Overview

The job is defined in `00_job_preprocessing_train.yaml` and orchestrates the following steps:

- Loading EMAT sensor files
- Cleaning sensor data
- Sampling sensor data
- Normalizing sensor data
- Managing input/output storage resources

Each step is configurable via the YAML file.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations (assets) and their parameters.

#### **emat_sensor_data_cleaned**

```yaml
emat_sensor_data_cleaned:
  config:
    interpolate: true
    interpolation_type: nearest
```

EMAT sensor data is cleaned of possible NaN values, which can optionally be interpolated using different interpolation methods.

- **interpolate (`bool`)**: Enables or disables interpolation.
- **interpolation_type (`str`)**: Sets the interpolation method. Possible options are:
  - 'mean'
  - 'zeros'
  - 'linear'
  - 'nearest'
  - 'slinear'
  - 'cubic'
  - 'quintic'

#### **emat_sensor_data_sampled**

```yaml
emat_sensor_data_sampled:
  config:
    a_scan_stride: 4
    ascan_start: 5
    ascan_stop: 108
    num_of_partitions: 2
    save: false
```

Configures the sampling of cleaned EMAT sensor data (B-Scan). You can crop each B-Scan in the A-Scan direction, apply a stride along the sample axis, or resample the B-Scans in the sample direction.

- **a_scan_stride (`int`)**: Sets the stride for sampling along the B-Scan sample axis.
- **ascan_start (`int`)/ascan_stop (`int`)**: Defines the cropping range for each A-Scan.
- **num_of_partitions (`int`)**: Splits each B-Scan into the specified number of partitions for sampling.
- **save (`bool`)**: Enables or disables saving the sampled data to output storage.

#### **load_emat_sensor_files**

```yaml
load_emat_sensor_files:
  config:
    config_type: short_config
    filter_string: state_config
    file_extension: .hdf5
    start_time: 2025-06-11 12:00:00
    stop_time: 2025-06-11 13:30:00
    measurements_to_load:
      - 04F_04F_00
      - 04F_04F_01
      # ... more measurement IDs ...
```

Configure the loading of raw EMAT sensor data from the specified input storage by filtering with a time window, file extension, or specific strings within file names. For each matching raw EMAT sensor data file, the defined measurements can be loaded as B-Scans.

- **config_type (`str`)**: Specifies the type of configuration for loading.
- **filter_string (`str`)**: Filters file names using the provided string.
- **file_extension (`str`)**: Specifies the file type to load.
- **start_time (`str`)/stop_time (`str`)**: Defines the time window for loading files.
- **measurements_to_load (`list[str]`)**: Lists the measurement IDs to load from each matching EMAT sensor data file.

#### **normalization_parameters**

```yaml
normalization_parameters:
  config:
    reset_parameters: true
    window_size: 100
```

Normalization parameters are calculated using an exponentially moving average (EMA) over all B-Scans, resulting in smoothed mean and maximum values. The alpha value in each iteration is determined by the previous number of normalization iterations and the defined window size.

- **reset_parameters (`bool`)**: Whether to reset normalization parameters.
- **window_size (`int`)**: Window size for normalization.

______________________________________________________________________

### **resources**

Defines storage locations for input and output data.

#### **input_storage**

```yaml
input_storage:
  config:
    experiment_id: default_experiment
    input_base_path: ./data/iothub
    sensor_id: default_sensor
```

- **experiment_id (`str`)**: Experiment identifier.
- **input_base_path (`str`)**: Path to input data (local or Azure).
- **sensor_id (`str`)**: Sensor identifier.

#### **output_storage**

```yaml
output_storage:
  config:
    experiment_id: default_experiment
    output_base_path: ./data/results
    sensor_id: default_sensor
```

- **output_base_path (`str`)**: Path to output data (local or Azure).

> Note that the path within the storage locations is built as `base_path/sensor_id/experiment_id`, where the data is placed in a subfolder named after this job (defined in `filenames.py`).

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above, if present).

- Jobs do not need to be run sequentially, but all required outputs must be present in the appropriate storage locations before starting this job.

1. **Edit the YAML file** to match your experiment, sensor, and data locations.

1. **(Optional) Switch to Azure storage** by uncommenting and editing the relevant lines:

```yaml
# input_base_path: az://iothub
# sensor_id: rofm-emat-n01-0006
```

1. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

```powershell
dagster job execute `
  -m flowanalyzer.definitions `
  -j 00_job_preprocessing_train `
  --config "./configs/jobs/train/00_job_preprocessing_train.yaml"
```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.
- **Extensibility**: Add new assets or modify configs for custom preprocessing workflows.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/preprocessing` and update the YAML as needed for your use case.**
