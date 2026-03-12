# Job Setup Guide: Fingerprint Inference

This guide explains how to configure and run the **fingerprint inference job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job computes fingerprints (embeddings) from EMAT sensor data using a fitted fingerprint model. It supports sensor-triggered execution with different configurations running concurrently. The pipeline loads sensor files, loads the fitted model from MLflow, and processes data in batches to generate HDF5 embedding files. A failure hook automatically cleans up temporary run folders on error.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- A fitted fingerprint model must be available in MLflow (produced by `00_job_fingerprint_fitting`).
- Raw EMAT sensor data files must be available in the configured `emat_input_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `01_job_fingerprint_inference.yaml` and orchestrates the following 5 ops:

1. `save_sensor_configuration_op` — Save the current job configuration for sensor-triggered reruns (skips remaining ops when in configuration mode)
2. `empty_processed_files_op` — Optionally clear previously processed files to force reprocessing
3. `collect_sensor_files_op` — Collect EMAT sensor files from storage within a time range
4. `load_fingerprint_model_op` — Load the fitted fingerprint model from MLflow
5. `compute_fingerprints_op` — Process sensor data in batches and generate embeddings saved as HDF5 files

> **Sensor-Triggered Execution:** This job can be triggered by a Dagster sensor. When `save_as_sensor_config` is `true`, the job runs in configuration mode — it saves the configuration for future sensor-triggered runs and skips the actual inference ops. When `false`, the job processes sensor data normally.

> **Note:** On failure, the `failure_hook_cleanup_job_run_folder` hook removes temporary run folders to prevent stale data.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **compute_fingerprints_op**

```yaml
compute_fingerprints_op:
  config:
    batch_size: 5
```

Configures batch processing for fingerprint generation.

- **batch_size (`int`)**: Number of sensor files to process in each batch. Lower values reduce memory usage; higher values improve throughput.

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

> **Note:** The remaining ops (`save_sensor_configuration_op` and `empty_processed_files_op`) run with internally derived parameters from their respective resources (`set_configuration` and `empty_processed`).

______________________________________________________________________

### **resources**

Defines storage locations and automation configuration.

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

#### **empty_processed**

```yaml
empty_processed:
  config:
    empty_processed: false
```

- **empty_processed (`bool`)**: Whether to clear previously processed file timestamps, forcing the job to reprocess all files. Set to `true` when you want to regenerate all embeddings.

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

- **save_as_sensor_config (`bool`)**: Whether to save the current job configuration as a sensor configuration for automated reruns. When `true`, the job saves the configuration and skips actual inference.

> **Note:** The `mlflow_resource` and `configuration_storage` resources are also required by this job but use default configuration. Add explicit sections to the YAML if you need to override defaults. The path within storage locations is built as `base_path/sensor_id/experiment_id`, where data is placed in a subfolder named after this job.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - A fitted fingerprint model must be available in MLflow.
   - Raw EMAT sensor data must be available at the configured input path.

2. **Edit the YAML file** to match your experiment, sensor, and data locations.

3. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # emat_input_storage:
   #   config:
   #     input_base_path: az://iothub
   # output_storage:
   #   config:
   #     output_base_path: az://results
   ```

4. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 01_job_fingerprint_inference `
     --config "./configs/jobs/fingerprint/01_job_fingerprint_inference.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Sensor-Triggered Mode**: To set up sensor-triggered execution, first run the job with `save_as_sensor_config: true` to save the configuration. Subsequent runs will be triggered automatically by the Dagster sensor.
- **Reprocessing**: Set `empty_processed: true` to force reprocessing of all sensor files, even if they were previously processed.
- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **MLflow Tracking**: Preprocessing configs and normalization parameters are loaded from the model's MLflow run. Use `poe mlflow-ui` to inspect artifacts.
- **Debugging**: Use Dagster logs to monitor each step. The failure hook ensures temporary folders are cleaned up on error.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/fingerprint` and update the YAML as needed for your use case.**
