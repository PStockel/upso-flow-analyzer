# Job Setup Guide: Fingerprint Model Fitting

This guide explains how to configure and run the **fingerprint model fitting job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job fits normalization parameters for a fingerprint model on new EMAT sensor data. It loads a pretrained backbone model from MLflow, collects sensor files, transfers preprocessing configurations from the base model, fits normalization parameters on sampled B-scan data, and logs the updated model back to MLflow. A failure hook automatically cleans up temporary run folders on error.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- A trained or pretrained backbone model must be registered in MLflow (produced by `51_job_backbone_training` or `52_job_register_pretrained_backbone`).
- Raw EMAT sensor data files must be available in the configured `emat_input_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `00_job_fingerprint_fitting.yaml` and orchestrates the following 6 ops:

1. `load_fingerprint_model_op` — Load a pretrained fingerprint model from MLflow by alias, version, or run ID
1. `collect_sensor_files_op` — Collect EMAT sensor files from storage within a time range
1. `transfer_preprocessing_configs_op` — Transfer preprocessing configurations (loading, cleaning, sampling) from the base model's MLflow run, falling back to resource config if not found
1. `fit_normalization_parameters_op` — Fit B-scan normalization parameters (mean, max, std) on sampled sensor data
1. `log_fingerprint_model_op` — Log the fitted model, parameters, and sensor metadata to MLflow

The `transfer_preprocessing_configs_op` outputs three configs (`LoadMeasurementsConfig`, `CleaningConfig`, `SamplingConfig`) that are consumed by `fit_normalization_parameters_op`.

> **Note:** On failure, the `failure_hook_cleanup_job_run_folder` hook removes temporary run folders to prevent stale data.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_fingerprint_model_op**

```yaml
load_fingerprint_model_op:
  config:
    alias: champion
    registered_model_name: bb-pretrainedresnet
    run_id: ''
    version: 0
```

Configures which fingerprint model to load from MLflow. The model can be identified by alias, version, or run ID.

- **registered_model_name (`str`)**: Name of the registered model in MLflow (e.g., `bb-pretrainedresnet`).
- **alias (`str`)**: Model alias to load (e.g., `champion`). Takes priority over version when both are set.
- **version (`int`)**: Model version number. Used when alias is not set and run_id is empty.
- **run_id (`str`)**: Specific MLflow run ID. When non-empty, loads the model from that exact run.

#### **collect_sensor_files_op**

```yaml
collect_sensor_files_op:
  config:
    file_extension: .hdf5
    filter_string: mux_config
    start_time: 2025-08-22 00:00:00
    stop_time: 2025-08-23 00:00:00
```

Configures which EMAT sensor files to collect from `emat_input_storage`. Filters by time window, file extension, and filename pattern.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `mux_config`).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

#### **log_fingerprint_model_op**

```yaml
log_fingerprint_model_op:
  config:
    register_model: false
```

Configures model logging to MLflow after fitting.

- **register_model (`bool`)**: Whether to register the model in the MLflow Model Registry after logging. Set to `true` to make the model available for downstream jobs.

> **Note:** The remaining ops (`transfer_preprocessing_configs_op` and `fit_normalization_parameters_op`) run with internally derived parameters — `transfer_preprocessing_configs_op` loads configs from the base model's MLflow run (falling back to `fp_preprocessing_config` resource settings), and `fit_normalization_parameters_op` consumes those configs along with `fp_preprocessing_config` resource settings for batch size, sampling fraction, and normalization metric.

______________________________________________________________________

### **resources**

Defines storage locations and preprocessing configuration.

#### **emat_input_storage**

```yaml
emat_input_storage:
  config:
    experiment_id: LCU_Foster_Separator_801
    sensor_id: rofm-n01-0006
    subfolder: wf
```

- **sensor_id (`str`)**: Sensor identifier.
- **experiment_id (`str`)**: Experiment identifier.
- **subfolder (`str`)**: Subfolder within the input storage (e.g., `wf` for waveform data).

> **Note:** The `input_base_path` parameter defaults to the environment variable or a local path and can be omitted when using the default.

#### **fp_preprocessing_config**

```yaml
fp_preprocessing_config:
  config:
    a_scan_stride: 4
    ascan_start: 5
    ascan_stop: 108
    batch_size: 100
    interpolate: true
    interpolation_type: nearest
    measurements_to_load:
    - '04F_04F_00'
    - '03F_03F_00'
    - '02F_02F_00'
    - '01F_01F_00'
    - '00F_00F_00'
    - '04F_12B_00'
    - '03F_11B_00'
    - '02F_10B_00'
    - '01F_09B_00'
    - '00F_08B_00'
    - '07F_11B_00'
    - '11B_07F_00'
    - '02F_14B_00'
    - '14B_02F_00'
    - '06F_10B_00'
    - '10B_02F_00'
    normalization_metric: max
    num_of_partitions: 2
    reset_parameters: true
    sampling_fraction: 0.1
```

Configures preprocessing parameters for B-scan data. These settings are used as fallback when configs cannot be loaded from the base model's MLflow run, and also control batch processing and normalization.

- **batch_size (`int`)**: Number of sensor files to process in each batch.
- **sampling_fraction (`float`)**: Fraction of files to sample for fitting normalization parameters.
- **measurements_to_load (`list[str]`)**: List of measurement channel identifiers to load from HDF5 files.
- **ascan_start (`int`)**: Start index for A-scan sampling.
- **ascan_stop (`int`)**: Stop index for A-scan sampling.
- **a_scan_stride (`int`)**: Stride for A-scan subsampling.
- **num_of_partitions (`int`)**: Number of partitions for data sampling.
- **normalization_metric (`str`)**: Metric for B-scan normalization (e.g., `max`, `std`).
- **interpolate (`bool`)**: Whether to interpolate missing values in sensor data during cleaning.
- **interpolation_type (`str`)**: Interpolation method (e.g., `nearest`).
- **reset_parameters (`bool`)**: Whether to reset and refit normalization parameters from scratch. When `false`, attempts to load existing parameters from the base model.

#### **output_storage**

```yaml
output_storage:
  config:
    experiment_id: LCU_Foster_Separator_801
    sensor_id: rofm-n01-0006
```

- **output_base_path (`str`)**: Path to output data (local or Azure). Defaults to environment variable or local path.
- **sensor_id (`str`)**: Sensor identifier.
- **experiment_id (`str`)**: Experiment identifier.

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

- **save_as_sensor_config (`bool`)**: Whether to save the current job configuration as a sensor configuration for automated reruns.

> **Note:** The `mlflow_resource` is also required by this job but uses default configuration (tracking URI and artifact location from environment variables). Add an explicit `mlflow_resource` section to the YAML if you need to override these defaults. The path within storage locations is built as `base_path/sensor_id/experiment_id`, where data is placed in a subfolder named after this job.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - A pretrained backbone model must be registered in MLflow.
   - Raw EMAT sensor data must be available at the configured input path.

1. **Edit the YAML file** to match your experiment, sensor, and data locations.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # emat_input_storage:
   #   config:
   #     input_base_path: az://iothub
   # output_storage:
   #   config:
   #     output_base_path: az://results
   ```

1. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 00_job_fingerprint_fitting `
     --config "./configs/jobs/fingerprint/00_job_fingerprint_fitting.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **MLflow Tracking**: The fitted model and normalization parameters are logged to MLflow. Use `poe mlflow-ui` to inspect runs.
- **Reset Parameters**: Set `reset_parameters: true` to force refitting normalization from scratch, or `false` to reuse parameters from the base model.
- **Model Registration**: Set `register_model: true` in `log_fingerprint_model_op` to register the fitted model for downstream inference.
- **Debugging**: Use Dagster logs to monitor each step. The failure hook ensures temporary folders are cleaned up on error.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/fingerprint` and update the YAML as needed for your use case.**
