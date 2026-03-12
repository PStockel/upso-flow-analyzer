# Job Setup Guide: Preprocess Gaslift Data

This guide explains how to configure and run the **gaslift data preprocessing job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job preprocesses raw gaslift reference data from CSV files into cleaned, time-aligned Parquet files. The pipeline loads raw gaslift data with configurable column mappings, aligns timestamps with timezone conversion and time windowing, and saves the processed output. The gaslift data is used alongside reference flow data for separator well analysis.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw gaslift data files (CSV) must be available in the configured `reference_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `11_job_preprocess_gaslift.yaml` and orchestrates the following 3 ops:

1. `load_raw_gaslift_op` — Load raw gaslift data from CSV files with configurable column indices for time and gaslift measurements
2. `align_time_gaslift_op` — Apply time windowing and compute unix timestamps with timezone conversion
3. `save_gaslift_output_op` — Save processed gaslift data to output storage

Each step is configurable via the YAML file.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_raw_gaslift_op**

```yaml
load_raw_gaslift_op:
  config:
    file_extension: csv
    filter_string: Foster
    gaslift_columns:
    - 4
    - 5
    - 6
    header:
    - 0
    time_column: 0
```

Configures how raw gaslift data files are loaded. Maps CSV columns to time and gaslift measurement data.

- **filter_string (`str`)**: Pattern to match within filenames for file selection (e.g., `Foster`).
- **file_extension (`str`)**: File type to load (e.g., `csv`).
- **header (`list[int]`)**: Row indices to use as column headers.
- **time_column (`int`)**: Column index for time data.
- **gaslift_columns (`list[int]`)**: Column indices for gaslift measurement data (e.g., columns 4, 5, 6 for different gaslift injection points).

#### **align_time_gaslift_op**

```yaml
align_time_gaslift_op:
  config:
    compute_unix_timestamp:
      timezone: America/North_Dakota/Center
    time_window:
      start_time: 2020-01-01 00:00:00
      stop_time: 2030-12-31 00:00:00
```

Configures time alignment with windowing and unix timestamp computation. Reuses the same `AlignTimeConfig` as the reference preprocessing job.

- **time_window.start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **time_window.stop_time (`str`)**: End of the time window.
- **compute_unix_timestamp.timezone (`str | None`)**: Timezone for converting local timestamps to unix time. Uses IANA timezone names (e.g., `America/North_Dakota/Center`).

#### **save_gaslift_output_op**

```yaml
save_gaslift_output_op:
  config:
    file_extension: parquet
```

Configures the output file format.

- **file_extension (`str`)**: Output file format (e.g., `parquet`).

______________________________________________________________________

### **resources**

Defines storage locations for input and output data.

#### **reference_storage**

```yaml
reference_storage:
  config:
    experiment_id: manual_export
    reference_base_path: az://reference
    separator_id: LCU_Foster_Separator_801
```

- **reference_base_path (`str`)**: Path to raw gaslift data (local path or Azure blob, e.g., `az://reference`).
- **separator_id (`str`)**: Separator identifier used to locate gaslift files.
- **experiment_id (`str`)**: Experiment identifier for the gaslift data export.

#### **reference_output_storage**

```yaml
reference_output_storage:
  config:
    reference_out_base_path: az://results
    separator_id: LCU_Foster_Separator_801
```

- **reference_out_base_path (`str`)**: Path to save preprocessed gaslift data (local or Azure).
- **separator_id (`str`)**: Separator identifier used to organize output files.

> **Note:** The path within storage locations is built as `base_path/separator_id/experiment_id` (for input) or `base_path/separator_id` (for output), where the data is placed in a `cleaned_gaslift` subfolder.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Raw gaslift data files must be available at the configured input path.

2. **Edit the YAML file** to match your separator, experiment, and data locations. Pay special attention to column indices in `load_raw_gaslift_op` as these depend on your CSV file format.

3. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # reference_storage:
   #   config:
   #     reference_base_path: az://reference
   # reference_output_storage:
   #   config:
   #     reference_out_base_path: az://results
   ```

4. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 11_job_preprocess_gaslift `
     --config "./configs/jobs/preprocess_reference/11_job_preprocess_gaslift.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Column Indices**: The column indices are zero-based and must match your CSV file structure. Gaslift columns typically correspond to different injection points.
- **Time Window**: Use a wide time window (e.g., 2020–2030) to include all available data, or narrow it to process specific periods.
- **Timezone**: Ensure the timezone matches your gaslift data source. The `America/North_Dakota/Center` timezone handles DST conversion for US Central Time.
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/preprocess_gaslift` and update the YAML as needed for your use case.**
