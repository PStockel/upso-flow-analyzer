# Job Setup Guide: Flow Feature Inference

This guide explains how to configure and run the **flow feature inference job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job generates flow feature predictions from datahandler outputs using a trained FlowFeatureModel. The pipeline collects datahandler result files, extracts direct signal magnitudes, loads a fitted model from MLflow, and computes flow features (e.g., liquid coverage, flow stability) using spectral analysis. Results are saved as Parquet files for downstream analysis.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Datahandler output files (HDF5) must be available in the configured `datahandler_input_storage` (produced by `60_job_datahandler_emulation` or `01_job_fingerprint_inference`).
- A fitted FlowFeatureModel must be available in MLflow (produced by `61_job_flowfeature_fitting`).

______________________________________________________________________

## 1. Overview

The job is defined in `62_job_flowfeature_inference.yaml` and orchestrates the following 4 ops:

1. `collect_datahandler_files_op` — Collect datahandler result files from storage within a time range
2. `extract_direct_signal_magnitudes_op` — Extract direct signal magnitudes from the collected datahandler files
3. `load_flowfeature_model_op` — Load a fitted FlowFeatureModel from MLflow
4. `predict_flowfeatures_op` — Generate flow feature predictions using spectral analysis and save results as Parquet files

Each step is configurable via the YAML file.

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
    start_time: 2025-11-01 00:00:00
    stop_time: 2026-01-01 00:00:00
```

Configures which datahandler files to collect from `datahandler_input_storage`. Filters by time window, file extension, and filename pattern.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `mux_config`).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

#### **load_flowfeature_model_op**

```yaml
load_flowfeature_model_op:
  config:
    run_id: ""
    registered_model_name: "fr-flowfeature-Pt06-LCU_Foster_Separator_801"
    version: 0
    alias: "champion"
```

Configures which FlowFeatureModel to load from MLflow. The model can be identified by alias, version, or run ID.

- **registered_model_name (`str`)**: Name of the registered model in MLflow (e.g., `fr-flowfeature-Pt06-LCU_Foster_Separator_801`).
- **alias (`str`)**: Model alias to load (e.g., `champion`). Takes priority when set.
- **version (`int`)**: Model version number. Used when alias is empty and run_id is empty.
- **run_id (`str`)**: Specific MLflow run ID. When non-empty, loads the model from that exact run.

#### **predict_flowfeatures_op**

```yaml
predict_flowfeatures_op:
  config:
    period_of_interest_min: 60
    period_of_interest_max: 3600
    min_cycle_count: 3
    window: 3600
    feature_keys:
      - liquid_coverage
      - flow_stability
    data_tag: "slug_regime"
    log_feature_plots: false
```

Configures flow feature prediction using spectral analysis.

- **period_of_interest_min (`float`)**: Minimum period of interest in seconds for spectral analysis.
- **period_of_interest_max (`float`)**: Maximum period of interest in seconds.
- **min_cycle_count (`float`)**: Minimum number of cycles required within the analysis window.
- **window (`float`)**: Analysis window duration in seconds (e.g., `3600` = 1 hour).
- **feature_keys (`list[str]`)**: List of flow feature keys to compute (e.g., `liquid_coverage`, `flow_stability`, `roll_mean_of_ds`, `roll_min_of_ds`, `roll_max_of_ds`, `roll_std_of_ds`).
- **data_tag (`str`)**: Tag for the output data (e.g., `slug_regime`). Used in output filenames.
- **log_feature_plots (`bool`)**: Whether to log feature plots to MLflow as artifacts.

> **Note:** The `extract_direct_signal_magnitudes_op` runs with internally derived parameters from its resources.

______________________________________________________________________

### **resources**

Defines storage locations, tracking, and automation configuration.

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

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

- **save_as_sensor_config (`bool`)**: Whether to save the current job configuration as a sensor configuration for automated reruns.

> **Note:** The path within storage locations is built as `base_path/sensor_id/experiment_id`, where data is placed in a subfolder named after this job.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Datahandler output files must be available at the configured input path.
   - A fitted FlowFeatureModel must be registered in MLflow.

2. **Edit the YAML file** to match your experiment, sensor, model, and data locations.

3. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # datahandler_input_storage:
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
     -j 62_job_flowfeature_inference `
     --config "./configs/jobs/flowregime/62_job_flowfeature_inference.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **MLflow Tracking**: Flow feature predictions and optional plots are logged to MLflow. Use `poe mlflow-ui` to inspect runs.
- **Feature Selection**: Adjust `feature_keys` to compute only the flow features you need. Available features include `liquid_coverage`, `flow_stability`, and rolling statistics of direct signal (`roll_mean_of_ds`, `roll_min_of_ds`, `roll_max_of_ds`, `roll_std_of_ds`).
- **Spectral Window**: The `window` parameter controls the analysis window. Larger windows provide more stable estimates but reduce time resolution.
- **Feature Plots**: Set `log_feature_plots: true` to generate and log diagnostic plots to MLflow for visual inspection.
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/flowregime` and update the YAML as needed for your use case.**
