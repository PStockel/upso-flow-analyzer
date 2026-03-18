# Job Setup Guide: Datahandler Emulation (Feature Extraction)

This guide explains how to configure and run the **datahandler emulation job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job emulates the hu-apps datahandler to extract human-engineered features from EMAT sensor data. The pipeline collects sensor files and processes them through the `MpfMuxDataHandlerShortConfig` to extract signal features (e.g., Doppler velocity, gas void fraction). Results are saved as HDF5 files for downstream flow regime analysis.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw EMAT sensor data files must be available in the configured `emat_input_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `60_job_datahandler_emulation.yaml` and orchestrates the following 2 ops:

1. `collect_sensor_files_op` — Collect EMAT sensor files from storage within a time range
1. `extract_datahandler_features_op` — Process sensor files through datahandler emulation to extract features and save as HDF5

The `extract_datahandler_features_op` runs with internally derived parameters — it uses the `DataHandlerConfig` (with `config_id`) from the op's default configuration and accesses `emat_input_storage`, `output_storage`, and `set_configuration` resources.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **collect_sensor_files_op**

```yaml
collect_sensor_files_op:
  config:
    file_extension: .hdf5
    filter_string: mux_config
    start_time: 2025-09-13 12:00:00
    stop_time: 2025-09-13 12:10:00
```

Configures which EMAT sensor files to collect from `emat_input_storage`. Filters by time window, file extension, and filename pattern.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `mux_config`).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

______________________________________________________________________

### **resources**

Defines storage locations and job settings.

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
     -j 60_job_datahandler_emulation `
     --config "./configs/jobs/features/60_job_datahandler_emulation.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Datahandler Config ID**: The `config_id` parameter in `DataHandlerConfig` identifies which datahandler configuration to emulate. The default value references a specific hu-apps configuration.
- **Downstream Usage**: The extracted features (HDF5 files) are used by the flowregime jobs (`61_job_flowfeature_fitting` and `62_job_flowfeature_inference`).
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/features` and update the YAML as needed for your use case.**
