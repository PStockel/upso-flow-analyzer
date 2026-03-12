# Job Setup Guide: Flow Feature Model Fitting

This guide explains how to configure and run the **flow feature model fitting job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job fits a `FlowFeatureModel` on direct signal data extracted from datahandler outputs. The pipeline collects datahandler result files (HDF5 embeddings), extracts direct signal magnitudes, and trains a flow feature model that characterizes flow regime properties. The fitted model is logged to MLflow for downstream inference.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Datahandler output files (HDF5) must be available in the configured `datahandler_input_storage` (produced by `60_job_datahandler_emulation` or `01_job_fingerprint_inference`).

______________________________________________________________________

## 1. Overview

The job is defined in `61_job_flowfeature_fitting.yaml` and orchestrates the following 3 ops:

1. `collect_datahandler_files_op` — Collect datahandler result files from storage within a time range
1. `extract_direct_signal_magnitudes_op` — Extract direct signal magnitudes from the collected datahandler files
1. `fit_flowfeature_model_op` — Fit a FlowFeatureModel on the extracted direct signals and log to MLflow

All ops run with internally derived parameters — only the `collect_datahandler_files_op` has configurable parameters in the YAML.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **collect_datahandler_files_op**

```yaml
collect_datahandler_files_op:
  config:
    file_extension: .hdf5
    filter_string: mux_config
    start_time: 2025-11-01 07:00:00
    stop_time: 2025-11-05 09:00:00
```

Configures which datahandler files to collect from `datahandler_input_storage`. Filters by time window, file extension, and filename pattern.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `mux_config`).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

> **Note:** The remaining ops (`extract_direct_signal_magnitudes_op` and `fit_flowfeature_model_op`) run with internally derived parameters from their resources.

______________________________________________________________________

### **resources**

Defines storage locations and tracking configuration.

#### **datahandler_input_storage**

```yaml
datahandler_input_storage:
  config:
    experiment_id: LCU_Foster_Separator_801
    sensor_id: rofm-n01-0006
    subfolder: res
```

- **input_base_path (`str`)**: Path to input data (local path or Azure blob). Defaults to environment variable or local path.
- **sensor_id (`str`)**: Sensor identifier.
- **experiment_id (`str`)**: Experiment identifier.
- **subfolder (`str`)**: Subfolder within the input storage (e.g., `res` for results from a prior job).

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

#### **mlflow_resource**

```yaml
mlflow_resource:
  config:
    tracking_uri: databricks
```

- **tracking_uri (`str`)**: MLflow tracking server URI (e.g., `databricks` for Databricks-hosted MLflow, or a local URI).
- **artifact_location (`str`)**: Optional artifact storage location. Defaults to MLflow default.

> **Note:** The path within storage locations is built as `base_path/sensor_id/experiment_id`, where data is placed in a subfolder named after this job.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Datahandler output files must be available at the configured input path.

1. **Edit the YAML file** to match your experiment, sensor, and data locations.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # datahandler_input_storage:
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
     -j 61_job_flowfeature_fitting `
     --config "./configs/jobs/flowregime/61_job_flowfeature_fitting.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **MLflow Tracking**: The fitted FlowFeatureModel is logged to MLflow. Use `poe mlflow-ui` to inspect runs and model artifacts.
- **Downstream Usage**: The fitted model is loaded by `62_job_flowfeature_inference` for generating flow feature predictions.
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/flowregime` and update the YAML as needed for your use case.**
