# Job Setup Guide: Preprocess Field Process Data

This guide explains how to configure and run the **field process data preprocessing job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job preprocesses raw field process data (oil, gas, water production volumes, pressures, and other measurements) from CSV/Excel files into cleaned, time-aligned, and structured Parquet files. The pipeline loads raw process data, aligns timestamps, extracts reference flow data, calculates welltest data from process measurements, processes gaslift data, standardizes all data types, calculates flow rates, assigns wells to reference data, and saves processed output.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw process data files (CSV/Excel) must be available in the configured `reference_storage`.
- A valid field mapping configuration file must be present to map sensor names to well names and separators.

______________________________________________________________________

## 1. Overview

The job is defined in `10_job_preprocess_field_process_data.yaml` and orchestrates the following ops:

1. `empty_processed_files_op` — Optionally empty previously processed files from storage
1. `save_sensor_configuration_op` — Save sensor configuration for future reference
1. `load_field_mapping_op` — Load field mapping configuration for well/separator assignments
1. `load_raw_process_data_op` — Load raw process data from CSV/Excel files
1. `align_time_process_data_op` — Apply time windowing and compute unix timestamps
1. `calculate_welltest_op` — Calculate welltest data from process measurements
1. `standardize_welltest_op` — Standardize welltest column names and apply data cleaning
1. `combine_and_save_welltest_output_op` — Combine and save processed welltest data
1. `extract_reference_op` — Extract reference flow data from process data
1. `standardize_reference_op` — Standardize reference data column names and units
1. `calculate_flow_op` — Calculate flow rates from volume and time data
1. `assign_wells_to_reference_op` — Assign well names to reference data based on welltest
1. `save_reference_output_op` — Save processed reference data to output storage
1. `extract_gaslift_op` — Extract gaslift data from process data
1. `standardize_gaslift_op` — Standardize gaslift data format
1. `save_gaslift_output_op` — Save processed gaslift data
1. `log_processed_files_op` — Log which files have been processed

Each step is configurable via the YAML file.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_raw_process_data_op**

```yaml
load_raw_process_data_op:
  config:
    file_extension: parquet
    filter_string: decode
    header:
    - 0
    start_time: 2026-03-24 00:00:00
    stop_time: 2026-03-27 00:00:00
    time_format: ''
```

Configures how raw process data files are loaded from storage.

- **filter_string (`str`)**: Pattern to match within filenames for file selection (e.g., `decode`).
- **file_extension (`str`)**: File type to load (e.g., `parquet`, `csv`, `xlsx`).
- **header (`list[int]`)**: Row indices to use as column headers when reading tabular files.
- **start_time (`str`)**: Start of the time window for data filtering (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window for data filtering.
- **time_format (`str`)**: Optional time format string if timestamps need custom parsing.

#### **align_time_process_data_op**

```yaml
align_time_process_data_op:
  config:
    start_time: 2026-03-24 00:00:00
    stop_time: 2026-03-27 00:00:00
    timezone: UTC
```

Configures time alignment with windowing and timezone conversion for process data.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **timezone (`str`)**: Timezone for converting local timestamps to unix time (e.g., `UTC`, `America/North_Dakota/Center`).

#### **calculate_welltest_op**

```yaml
calculate_welltest_op:
  config:
    scheduling_type: spidervalve
```

Configures welltest calculation from process data measurements.

- **scheduling_type (`str`)**: Type of scheduling used for welltest (e.g., `spidervalve`, `manual`).

#### **standardize_reference_op**

```yaml
standardize_reference_op:
  config:
    apply_gas_standardization: false
    remove_duplicate_timestamp_rows: true
    remove_redundant_volume_rows: true
```

Configures standardization for reference data.

- **apply_gas_standardization (`bool`)**: Whether to apply gas volume standardization corrections.
- **remove_duplicate_timestamp_rows (`bool`)**: Whether to remove duplicate rows based on timestamps.
- **remove_redundant_volume_rows (`bool`)**: Whether to remove rows with redundant (duplicate) volume values.

#### **standardize_gaslift_op**

```yaml
standardize_gaslift_op:
  config:
    apply_gas_standardization: false
    remove_duplicate_timestamp_rows: true
    remove_redundant_volume_rows: true
```

Configures standardization for gaslift data (same parameters as reference standardization).

- **apply_gas_standardization (`bool`)**: Whether to apply gas volume standardization corrections.
- **remove_duplicate_timestamp_rows (`bool`)**: Whether to remove duplicate rows based on timestamps.
- **remove_redundant_volume_rows (`bool`)**: Whether to remove rows with redundant volume values.

#### **calculate_flow_op**

```yaml
calculate_flow_op:
  config:
    max_interval_seconds: 86400
    min_interval_seconds: 1
```

Configures flow rate calculation parameters.

- **max_interval_seconds (`int`)**: Maximum allowable time interval in seconds between consecutive measurements (default: 86400 = 24 hours).
- **min_interval_seconds (`int`)**: Minimum time interval in seconds to consider for flow calculations (default: 1 second).

#### **save_reference_output_op**

```yaml
save_reference_output_op:
  config:
    file_extension: parquet
```

Configures the output file format for reference data.

- **file_extension (`str`)**: Output file format (e.g., `parquet`, `csv`).

#### **save_gaslift_output_op**

```yaml
save_gaslift_output_op:
  config:
    file_extension: parquet
```

Configures the output file format for gaslift data.

- **file_extension (`str`)**: Output file format (e.g., `parquet`, `csv`).

#### **combine_and_save_welltest_output_op**

```yaml
combine_and_save_welltest_output_op:
  config:
    file_extension: parquet
```

Configures the output file format for welltest data.

- **file_extension (`str`)**: Output file format (e.g., `parquet`, `csv`).

______________________________________________________________________

### **resources**

Defines storage locations for input and output data, as well as operational flags.

#### **reference_storage**

```yaml
reference_storage:
  config:
    account_name: in
    field_id: iot-da70-yu21jul2500061
    reference_base_path: az://b18edb90-eace-45ff-bbea-357f7b204919
    subfolder: DA70 Device
```

Configures the input storage location for raw process data.

- **reference_base_path (`str`)**: Path to raw process data (local path or Azure blob, e.g., `az://container-id`).
- **field_id (`str`)**: Field identifier used to locate process data files.
- **subfolder (`str`)**: Subfolder within the base path containing the raw files.
- **account_name (`str`)**: Azure storage account name (if using Azure storage).

#### **reference_output_storage**

```yaml
reference_output_storage:
  config:
    field_id: XTO_Muller
    reference_out_base_path: ./data/results
```

Configures the output storage location for processed data.

- **reference_out_base_path (`str`)**: Path to save preprocessed reference data (local or Azure).
- **field_id (`str`)**: Field identifier used to organize output files.

#### **empty_processed**

```yaml
empty_processed:
  config:
    empty_processed: false
```

Controls whether to empty previously processed files before running.

- **empty_processed (`bool`)**: If `true`, removes previously processed files from output storage before processing new data.

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

Controls sensor configuration saving behavior.

- **save_as_sensor_config (`bool`)**: If `true`, saves the current configuration as sensor configuration for future reference.

> **Note:** The path within storage locations is built as `base_path/field_id/subfolder` for input, and `base_path/field_id` for output, where the data is placed in job-specific subfolders.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Raw process data files must be available at the configured input path.
   - A valid field mapping configuration must exist.

1. **Edit the YAML file** to match your field, data locations, and time windows.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   reference_storage:
     config:
       reference_base_path: az://your-container-id
       account_name: your-account-name
   ```

1. **Run the job** using one of the following methods:

   **Using the Dagster UI:**

   - Navigate to the Jobs section
   - Select `10_job_preprocess_field_process_data`
   - Click "Open Launchpad"
   - Paste your YAML configuration
   - Click "Launch Run"

   **Using the Dagster CLI:**

   ```bash
   dagster job execute -j job_preprocess_field_process_data -f flowanalyzer/definitions.py -c configs/jobs/reference/10_job_preprocess_field_process_data.yaml
   ```

______________________________________________________________________

## 4. Output

After successful execution, the job produces:

- **Reference Data**: Cleaned, time-aligned reference flow data saved in `reference_out_base_path/field_id/10_job_preprocess_field_process_data/cleaned_reference/`
- **Welltest Data**: Processed welltest data saved in `reference_out_base_path/field_id/10_job_preprocess_field_process_data/cleaned_welltest/`
- **Gaslift Data**: Processed gaslift data saved in `reference_out_base_path/field_id/10_job_preprocess_field_process_data/cleaned_gaslift/`
- **Processed Files Log**: A log of which raw files have been processed

All output files are saved in the configured `file_extension` format (typically Parquet for optimal performance).

______________________________________________________________________

## 5. Common Issues and Troubleshooting

**Issue:** Job fails with "No files found matching filter string"

- **Solution:** Verify that `filter_string` in `load_raw_process_data_op` matches your file naming convention. Check that files exist in the `reference_storage` path.

**Issue:** Time alignment produces empty results

- **Solution:** Ensure `start_time` and `stop_time` overlap with the actual data timestamps in your files. Check the `timezone` setting matches your data's timezone.

**Issue:** Field mapping errors

- **Solution:** Verify that your field mapping configuration file exists and contains valid well-to-separator mappings for your field.

**Issue:** Duplicate timestamp warnings

- **Solution:** Enable `remove_duplicate_timestamp_rows: true` in the standardization ops to automatically clean duplicates.

______________________________________________________________________

## 6. See Also

- [11_JOB_PREPROCESS_WELLTEST.md](11_JOB_PREPROCESS_WELLTEST.md) — Documentation for welltest-only preprocessing
- [Field Mapping Configuration](../../flowanalyzer/reference/FIELD_MAPPING.md) — Guide for configuring field mappings
- [AGENTS.md](../../../AGENTS.md) — General coding guidelines and conventions
