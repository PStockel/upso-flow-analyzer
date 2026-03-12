# Job Setup Guide: Preprocess Reference Data

This guide explains how to configure and run the **reference data preprocessing job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job preprocesses raw reference flow data (oil, gas, water production volumes) from CSV files into cleaned, time-aligned, and segmented Parquet files. The pipeline loads raw reference data, aligns timestamps with timezone conversion, standardizes column names and units, filters invalid data, calculates flow rates from volume measurements, segments data into well periods, and saves the processed output.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw reference data files (CSV) must be available in the configured `reference_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `10_job_preprocess_reference.yaml` and orchestrates the following 7 ops:

1. `load_raw_reference_op` — Load raw reference data from CSV files with configurable column mappings for oil, gas, and water phases
2. `align_time_reference_op` — Apply time windowing and compute unix timestamps with timezone conversion
3. `standardize_reference_op` — Standardize column names and remove redundant columns/rows
4. `filter_reference_op` — Filter data by removing unwanted columns or rows based on attribute criteria
5. `calculate_flow_op` — Calculate flow rates from volume and time data
6. `segment_reference_op` — Segment reference data into well periods based on timestamp gaps
7. `save_reference_output_op` — Save processed reference data to output storage

Each step is configurable via the YAML file.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_raw_reference_op**

```yaml
load_raw_reference_op:
  config:
    file_extension: csv
    filter_string: FosterCTB_2026-01-20T0000
    gas_data_column: 2
    gas_time_column: 0
    gas_unit: mscf
    header:
    - 0
    oil_data_column: 1
    oil_time_column: 0
    oil_unit: bbl
    water_data_column: 3
    water_time_column: 0
    water_unit: bbl
```

Configures how raw reference data files are loaded. Maps CSV columns to production phases (oil, gas, water).

- **filter_string (`str`)**: Pattern to match within filenames for file selection.
- **file_extension (`str`)**: File type to load (e.g., `csv`).
- **header (`list[int]`)**: Row indices to use as column headers.
- **oil_data_column (`int`)**: Column index for oil volume data.
- **oil_time_column (`int`)**: Column index for oil time data.
- **oil_unit (`str`)**: Unit of oil volume (e.g., `bbl` for barrels).
- **gas_data_column (`int`)**: Column index for gas volume data.
- **gas_time_column (`int`)**: Column index for gas time data.
- **gas_unit (`str`)**: Unit of gas volume (e.g., `mscf` for thousand standard cubic feet).
- **water_data_column (`int`)**: Column index for water volume data.
- **water_time_column (`int`)**: Column index for water time data.
- **water_unit (`str`)**: Unit of water volume (e.g., `bbl` for barrels).

#### **align_time_reference_op**

```yaml
align_time_reference_op:
  config:
    compute_unix_timestamp:
      timezone: America/North_Dakota/Center
    time_window:
      start_time: 2020-01-01 00:00:00
      stop_time: 2030-12-31 00:00:00
```

Configures time alignment with windowing and unix timestamp computation.

- **time_window.start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **time_window.stop_time (`str`)**: End of the time window.
- **compute_unix_timestamp.timezone (`str | None`)**: Timezone for converting local timestamps to unix time. Uses IANA timezone names (e.g., `America/North_Dakota/Center`).

#### **standardize_reference_op**

```yaml
standardize_reference_op:
  config:
    clean_redundant_columns: true
    clean_redundant_rows: true
```

Configures data standardization, including column name normalization and cleanup.

- **clean_redundant_columns (`bool`)**: Whether to remove duplicate or empty columns.
- **clean_redundant_rows (`bool`)**: Whether to remove duplicate or empty rows.

> **Note:** Additional parameters like `standardize_column_names` (index mappings, character replacements), `convert_units`, and `replace_characters` are available but typically use defaults. See `StandardizeConfig` in `flowanalyzer/preprocess_reference/configs.py` for full options.

#### **calculate_flow_op**

```yaml
calculate_flow_op:
  config:
    calculate_flow_rate:
      time_column: unix_timestamp
      volume_column: volume
```

Configures flow rate calculation from volume and time data.

- **calculate_flow_rate.time_column (`str`)**: Column name containing unix timestamps.
- **calculate_flow_rate.volume_column (`str`)**: Column name containing volume data.

> **Note:** An optional `interpolate` section with `frequency` and `method` parameters is also available for interpolating missing values.

#### **segment_reference_op**

```yaml
segment_reference_op:
  config:
    timestamp_clusterdiff: 3600
    timestamp_maxdiff: 21600
```

Configures segmentation of reference data into well periods based on timestamp gaps.

- **timestamp_maxdiff (`int`)**: Maximum allowable time difference in seconds between consecutive data points before a new segment is created (default: 21600 = 6 hours).
- **timestamp_clusterdiff (`int`)**: Minimum time difference in seconds between clusters to split them into separate segments (default: 3600 = 1 hour).

#### **save_reference_output_op**

```yaml
save_reference_output_op:
  config:
    file_extension: parquet
```

Configures the output file format.

- **file_extension (`str`)**: Output file format (e.g., `parquet`).

> **Note:** The `filter_reference_op` runs with internally derived parameters. Optional filtering by columns (`columns_to_remove`) and by attributes (`required_non_null`, `invalid_values_per_col`) can be configured via the YAML if needed. See `FilterConfig` in `flowanalyzer/preprocess_reference/configs.py`.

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

- **reference_base_path (`str`)**: Path to raw reference data (local path or Azure blob, e.g., `az://reference`).
- **separator_id (`str`)**: Separator identifier used to locate reference files.
- **experiment_id (`str`)**: Experiment identifier for the reference data export.

#### **reference_output_storage**

```yaml
reference_output_storage:
  config:
    reference_out_base_path: az://results
    separator_id: LCU_Foster_Separator_801
```

- **reference_out_base_path (`str`)**: Path to save preprocessed reference data (local or Azure).
- **separator_id (`str`)**: Separator identifier used to organize output files.

> **Note:** The path within storage locations is built as `base_path/separator_id/experiment_id` (for input) or `base_path/separator_id` (for output), where the data is placed in a subfolder named after this job.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Raw reference data files must be available at the configured input path.

2. **Edit the YAML file** to match your separator, experiment, and data locations. Pay special attention to column mappings in `load_raw_reference_op` as these depend on your CSV file format.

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
     -j 10_job_preprocess_reference `
     --config "./configs/jobs/preprocess_reference/10_job_preprocess_reference.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Column Mappings**: The column indices in `load_raw_reference_op` are zero-based and must match your CSV file structure.
- **Time Window**: Use a wide time window (e.g., 2020–2030) to include all available data, or narrow it to process specific periods.
- **Timezone**: Ensure the timezone matches your reference data source. The `America/North_Dakota/Center` timezone handles DST conversion for US Central Time.
- **Debugging**: Use Dagster logs to monitor each step and troubleshoot issues.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/preprocess_reference` and update the YAML as needed for your use case.**
