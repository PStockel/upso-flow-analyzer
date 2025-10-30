# Job Setup Guide: EMAT Sensor Data Postprocessing Training

This guide explains how to configure and run the **EMAT sensor data postprocessing training job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

In this job, the normalization parameters calculated during `00_job_preprocessing_train.yaml` are used for normalization. The normalized data is then used for inference with a pretrained encoder (stored in model storage) to generate flow embeddings. During postprocessing, a PCA is fitted to the flow embeddings to produce the postprocessing parameters, which are saved to this job's output storage.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- The normalization parameters from `00_job_preprocessing_train.yaml` must be present in the defined output storage.
- A trained or pretrained encoder must be available in the defined model storage for embedding generation. If you do not have a pretrained encoder, you can generate one by running `01_job_encoder_train.yaml`.

______________________________________________________________________

## 1. Overview

The job is defined in `02_job_postprocessing_train.yaml` and orchestrates the following steps:

- Loading EMAT sensor files
- Cleaning sensor data
- Sampling sensor data
- Generating embeddings using a trained encoder
- Calculating and saving postprocessing parameters (e.g., PCA for dimensionality reduction)
- Managing input/output/model storage resources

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

#### **emat_sensor_embeddings**

```yaml
emat_sensor_embeddings:
  config:
    id: resnet_encoder_v1
    type: resnet
    model_params:
      default: default
#    model_id: custom_encoder_v1
#    type: custom
#    model_params:
#      input_size: 1141652
#      output_channels: 128
#      output_size: 1141652
#      embedding_size: 10
```

Configures the embedding generation step using a trained encoder. You can select the encoder type (e.g., ResNet or Custom) and pass additional model parameters.

- **id (`str`)**: Unique identifier for the encoder model (must match the trained encoder).
- **type (`str`)**: Encoder type (`resnet` or `custom`).
- **model_params (`dict`)**: Dictionary of additional model parameters (for custom models).

#### **load_emat_sensor_files**

```yaml
load_emat_sensor_files:
  config:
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

- **filter_string (`str`)**: Filters file names using the provided string.
- **file_extension (`str`)**: Specifies the file type to load.
- **start_time (`str`)/stop_time (`str`)**: Defines the time window for loading files.
- **measurements_to_load (`list[str]`)**: Lists the measurement IDs to load from each matching EMAT sensor data file.

#### **postprocessing_parameters**

```yaml
postprocessing_parameters:
  config:
    reset_parameters: true
```

Configures the calculation and saving of postprocessing parameters (e.g., PCA for dimensionality reduction).

- **reset_parameters (`bool`)**: Whether to reset postprocessing parameters before updating.

______________________________________________________________________

### **resources**

Defines storage locations for input, output, and model data.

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

#### **model_storage**

```yaml
model_storage:
  config:
    model_base_path: ./data/models
```

- **model_base_path (`str`)**: Path to store model weights and artifacts.

#### **output_storage**

```yaml
output_storage:
  config:
    experiment_id: default_experiment
    output_base_path: ./data/results
    sensor_id: default_sensor
```

- **experiment_id (`str`)**: Experiment identifier.
- **output_base_path (`str`)**: Path to output data (local or Azure).
- **sensor_id (`str`)**: Sensor identifier.

> **Note**: The path within the input and output storage locations is built as `base_path/sensor_id/experiment_id`, where the data is placed in a subfolder named after this job (defined in `filenames.py`).

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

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
  -j 02_job_postprocessing_train `
  --config "./configs/jobs/train/02_job_postprocessing_train.yaml"
```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.
- **Extensibility**: Add new assets or modify configs for custom postprocessing workflows.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/fingerprint` and update the YAML as needed for your use case.**
