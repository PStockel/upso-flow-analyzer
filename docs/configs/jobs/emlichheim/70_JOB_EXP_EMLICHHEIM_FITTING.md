# Job Setup Guide: Emlichheim Noise Cleaning Model Fitting

This guide explains how to configure and run the **Emlichheim noise cleaning model fitting job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job fits a noise cleaning transfer function model for Emlichheim doppler signal extraction. The pipeline collects EMAT sensor files containing doppler noise data, fits the transfer function model on the collected doppler states, and logs the trained model to MLflow. The fitted model is used for downstream doppler velocity extraction from sensor data.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw EMAT sensor data files containing doppler noise measurements must be available in the configured `emat_input_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `70_job_exp_emlichheim_fitting.yaml` and orchestrates the following 3 ops:

1. `collect_sensor_files_op` — Collect EMAT sensor files from storage within a time range
1. `fit_noise_cleaning_model_op` — Fit a noise cleaning transfer function model on doppler states extracted from sensor data
1. `log_noise_cleaning_model_op` — Log the fitted model, metadata, and run configuration to MLflow

The `fit_noise_cleaning_model_op` and `log_noise_cleaning_model_op` run with internally derived parameters — `fit_noise_cleaning_model_op` automatically detects memory constraints and limits the number of files processed, while `log_noise_cleaning_model_op` handles MLflow logging and model tagging.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **collect_sensor_files_op**

```yaml
collect_sensor_files_op:
  config:
    file_extension: .hdf5
    filter_string: doppler_noise
    start_time: 2025-12-16 00:00:00
    stop_time: 2025-12-17 12:00:00
```

Configures which EMAT sensor files to collect from `emat_input_storage`. Filters by time window, file extension, and filename pattern.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `doppler_noise` for noise calibration data).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

______________________________________________________________________

### **resources**

Defines storage locations and job settings.

#### **emat_input_storage**

```yaml
emat_input_storage:
  config:
    experiment_id: Harbour_EM71_Doppler
    sensor_id: rofm-n01-0012
    subfolder: wf
```

- **sensor_id (`str`)**: Sensor identifier.
- **experiment_id (`str`)**: Experiment identifier.
- **subfolder (`str`)**: Subfolder within the input storage (e.g., `wf` for waveform data).

> **Note:** The `input_base_path` parameter defaults to the environment variable or a local path and can be omitted when using the default.

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

- **save_as_sensor_config (`bool`)**: Whether to save the current job configuration as a sensor configuration for automated reruns.

> **Note:** The `mlflow_resource` is also required by this job but uses default configuration. Add an explicit `mlflow_resource` section to the YAML if you need to override defaults. The path within storage locations is built as `base_path/sensor_id/experiment_id`.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Raw EMAT sensor data with doppler noise measurements must be available at the configured input path.

1. **Edit the YAML file** to match your experiment, sensor, and data locations.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # emat_input_storage:
   #   config:
   #     input_base_path: az://iothub
   ```

1. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 70_job_exp_emlichheim_fitting `
     --config "./configs/jobs/emlichheim/70_job_exp_emlichheim_fitting.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **MLflow Tracking**: The fitted noise cleaning model is logged to MLflow. Use `poe mlflow-ui` to inspect runs and model artifacts.
- **Memory Management**: The fitting op automatically detects memory constraints and limits the number of sensor files processed. Use sensor files with `doppler_noise` pattern for calibration data.
- **Downstream Usage**: The fitted model is loaded by `71_job_exp_emlichheim_inference` for doppler velocity extraction.
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/emlichheim` and update the YAML as needed for your use case.**
