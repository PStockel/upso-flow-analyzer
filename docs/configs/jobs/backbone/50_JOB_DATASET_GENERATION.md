# Job Setup Guide: Dataset Generation

This guide explains how to configure and run the **dataset generation job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job generates preprocessed datasets from EMAT sensor data for backbone model training. The pipeline collects raw sensor files, computes normalization parameters by sampling the data, preprocesses files in batches (cleaning, sampling, normalizing, and saving as dataset shards), and loads test reference data for evaluation datasets. The generated datasets are versioned and stored with metadata for downstream backbone training.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw EMAT sensor data files must be available in the configured `emat_input_storage`.
- Preprocessed reference data must be available in the configured `reference_output_storage` (produced by `10_job_preprocess_reference`).

______________________________________________________________________

## 1. Overview

The job is defined in `50_job_dataset_generation.yaml` and orchestrates the following 4 ops:

1. `collect_sensor_files_op` — Collect EMAT sensor files from storage within a time range
1. `compute_normalization_parameters_op` — Compute B-scan normalization parameters (mean, max, std) by sampling a fraction of the collected files
1. `preprocess_dataset_op` — Preprocess sensor data in batches (clean, sample, normalize) and save as dataset shards with metadata
1. `load_test_references_op` — Load preprocessed reference data for test dataset evaluation

Each step is configurable via the YAML file.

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
    start_time: 2025-08-22 00:00:00
    stop_time: 2025-08-23 00:00:00
```

Configures which EMAT sensor files to collect from `emat_input_storage`. Filters by time window, file extension, and filename pattern.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `mux_config`).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

#### **preprocess_dataset_op**

```yaml
preprocess_dataset_op:
  config:
    sub_folder: train
```

Configures the dataset preprocessing and output subfolder.

- **sub_folder (`str`)**: Dataset split subfolder (e.g., `train`, `test`, or `val`). Determines where preprocessed files are saved within the dataset directory. **Note** a full dataset contains each subfolder (e.g., `train`, `test`, or `val`).

#### **load_test_references_op**

```yaml
load_test_references_op:
  config:
    file_extension: .csv
    filter_str: ""
```

Configures loading of reference data for test dataset evaluation.

- **file_extension (`str`)**: Reference file type to load (e.g., `.csv`, `.parquet`).
- **filter_str (`str`)**: Optional pattern to filter reference filenames. Empty string matches all files.

> **Note:** The `compute_normalization_parameters_op` runs with internally derived parameters from the `dataset_pipeline_config` resource (batch size, sampling fraction, normalization metric).

______________________________________________________________________

### **resources**

Defines storage locations, preprocessing configuration, and job settings.

#### **dataset_pipeline_config**

```yaml
dataset_pipeline_config:
  config:
    a_scan_stride: 4
    ascan_start: 5
    ascan_stop: 108
    batch_size: 10
    dataset_name: backbone_dataset
    enable_temperature_correction: false
    latitude: 48.04951
    longitude: -103.42707
    measurements_to_load:
      - 04F_04F_00
      - 03F_03F_00
      - 02F_02F_00
      - 01F_01F_00
      - 00F_00F_00
      - 04F_12B_00
      - 03F_11B_00
      - 02F_10B_00
      - 01F_09B_00
      - 00F_08B_00
      - 07F_11B_00
      - 11B_07F_00
      - 02F_14B_00
      - 14B_02F_00
      - 06F_10B_00
      - 10B_02F_00
    normalization_metric: max
    num_of_partitions: 2
    sampling_fraction: 0.5
```

Configures preprocessing parameters for the dataset generation pipeline. Inherits from `PreprocessingConfig` and adds dataset-specific settings.

- **dataset_name (`str`)**: Name for the generated dataset (used for versioning and storage).
- **batch_size (`int`)**: Number of sensor files to process in each batch.
- **sampling_fraction (`float`)**: Fraction of files to sample for fitting normalization parameters.
- **measurements_to_load (`list[str]`)**: List of measurement channel identifiers to load from HDF5 files.
- **ascan_start (`int`)**: Start index for A-scan sampling.
- **ascan_stop (`int`)**: Stop index for A-scan sampling.
- **a_scan_stride (`int`)**: Stride for A-scan subsampling.
- **num_of_partitions (`int`)**: Number of partitions for data sampling.
- **normalization_metric (`str`)**: Metric for B-scan normalization (e.g., `max`, `std`).
- **enable_temperature_correction (`bool`)**: Whether to fetch and apply ambient temperature correction from OpenMeteo API.
- **latitude (`float`)**: Latitude for temperature data lookup (used when temperature correction is enabled).
- **longitude (`float`)**: Longitude for temperature data lookup.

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

#### **reference_output_storage**

```yaml
reference_output_storage:
  config:
    separator_id: LCU_Foster_Separator_801
```

- **reference_out_base_path (`str`)**: Path to preprocessed reference data (local or Azure). Defaults to environment variable or local path.
- **separator_id (`str`)**: Separator identifier used to locate reference files.

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

- **save_as_sensor_config (`bool`)**: Whether to save the current job configuration as a sensor configuration for automated reruns.

> **Note:** The `dataset_storage` resource is also required by this job but uses default configuration. Add an explicit `dataset_storage` section to the YAML if you need to override the default dataset base path. The path within storage locations is built as `base_path/sensor_id/experiment_id`.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Raw EMAT sensor data must be available at the configured input path.
   - Preprocessed reference data must be available (from `10_job_preprocess_reference`).

1. **Edit the YAML file** to match your experiment, sensor, and data locations.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # emat_input_storage:
   #   config:
   #     input_base_path: az://iothub
   # reference_output_storage:
   #   config:
   #     reference_out_base_path: az://results
   ```

1. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 50_job_dataset_generation `
     --config "./configs/jobs/backbone/50_job_dataset_generation.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Dataset Versioning**: The dataset is automatically versioned. Each run creates a new version with metadata including normalization parameters and preprocessing settings.
- **Temperature Correction**: Enable `enable_temperature_correction` to include ambient temperature data. Requires internet access for OpenMeteo API calls.
- **Sampling Fraction**: Increase `sampling_fraction` for more accurate normalization (slower), or decrease for faster processing.
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/datasets` and update the YAML as needed for your use case.**
