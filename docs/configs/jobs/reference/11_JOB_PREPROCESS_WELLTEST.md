# Job Setup Guide: Preprocess Welltest Data

This guide explains how to configure and run the **welltest data preprocessing job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job preprocesses raw welltest data (well production test measurements) from CSV/Excel files into cleaned, time-aligned, and standardized Parquet files. The pipeline loads raw welltest data with configurable column mappings, aligns timestamps with timezone conversion, standardizes data format, and saves the processed output.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- Raw welltest data files (CSV/Excel) must be available in the configured `reference_storage`.
- A valid field mapping configuration file must be present to map well names and separators.

______________________________________________________________________

## 1. Overview

The job is defined in `11_job_preprocess_welltest.yaml` and orchestrates the following 5 ops:

1. `load_field_mapping_op` — Load field mapping configuration for well/separator assignments
1. `load_raw_welltest_op` — Load raw welltest data from CSV/Excel files with configurable column mappings
1. `align_time_welltest_op` — Apply time windowing and compute unix timestamps with timezone conversion
1. `standardize_welltest_op` — Standardize column names and apply data cleaning
1. `combine_and_save_welltest_output_op` — Combine and save processed welltest data to output storage

Each step is configurable via the YAML file.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_raw_welltest_op**

```yaml
load_raw_welltest_op:
  config:
    end_time_column: 7
    file_extension: xlsx
    filter_string: WellTestReport
    gas_production_column: 12
    gas_unit: mcf
    header:
    - 0
    oil_production_column: 9
    oil_unit: bbl
    separator_name_column: 4
    start_time_column: 6
    water_production_column: 10
    water_unit: bbl
    well_name_column: 0
    casing_pressure_column: 13
    casing_pressure_unit: psi
    tubing_pressure_column: 14
    tubing_pressure_unit: psi
```

Configures how raw welltest data files are loaded. Maps Excel/CSV columns to welltest measurements.

- **filter_string (`str`)**: Pattern to match within filenames for file selection (e.g., `WellTestReport`).
- **file_extension (`str`)**: File type to load (e.g., `xlsx`, `csv`).
- **header (`list[int]`)**: Row indices to use as column headers.
- **well_name_column (`int`)**: Column index for well name identifier.
- **separator_name_column (`int`)**: Column index for separator name identifier.
- **start_time_column (`int`)**: Column index for test start time.
- **end_time_column (`int`)**: Column index for test end time.
- **oil_production_column (`int`)**: Column index for oil production volume.
- **oil_unit (`str`)**: Unit of oil production (e.g., `bbl` for barrels).
- **water_production_column (`int`)**: Column index for water production volume.
- **water_unit (`str`)**: Unit of water production (e.g., `bbl` for barrels).
- **gas_production_column (`int`)**: Column index for gas production volume.
- **gas_unit (`str`)**: Unit of gas production (e.g., `mcf` for thousand cubic feet, `mscf` for thousand standard cubic feet).
- **casing_pressure_column (`int`)**: Column index for casing pressure measurement.
- **casing_pressure_unit (`str`)**: Unit of casing pressure (e.g., `psi` for pounds per square inch).
- **tubing_pressure_column (`int`)**: Column index for tubing pressure measurement.
- **tubing_pressure_unit (`str`)**: Unit of tubing pressure (e.g., `psi`).

#### **align_time_welltest_op**

```yaml
align_time_welltest_op:
  config:
    timezone: America/North_Dakota/Center
    start_time: 2020-01-01 00:00:00
    stop_time: 2030-12-31 00:00:00
```

Configures time alignment with windowing and unix timestamp computation for welltest data.

- **start_time (`str`)**: Start of the time window for data filtering (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window for data filtering.
- **timezone (`str`)**: Timezone for converting local timestamps to unix time. Uses IANA timezone names (e.g., `America/North_Dakota/Center`, `UTC`).

> **Note:** The timezone should match the timezone of your welltest data timestamps. If your data is already in UTC, use `UTC`.

#### **standardize_welltest_op**

This op runs with internally derived parameters. No additional configuration is typically required in the YAML file. The standardization process:

- Standardizes column names to consistent internal format
- Removes duplicate timestamp rows
- Removes redundant volume rows
- Applies data type conversions

#### **combine_and_save_welltest_output_op**

This op also runs with internally derived parameters, using the field mapping to organize output by well and separator. The output configuration uses defaults but can be customized if needed.

______________________________________________________________________

### **resources**

Defines storage locations for input and output data.

#### **reference_storage**

```yaml
reference_storage:
  config:
    subfolder: welltest_report
    reference_base_path: ./data/reference
    field_id: LCU_Foster
```

Configures the input storage location for raw welltest data.

- **reference_base_path (`str`)**: Path to raw welltest data (local path or Azure blob, e.g., `./data/reference` or `az://reference`).
- **field_id (`str`)**: Field identifier used to locate welltest files.
- **subfolder (`str`)**: Subfolder within the base path containing the raw welltest files.

#### **reference_output_storage**

```yaml
reference_output_storage:
  config:
    reference_out_base_path: ./data/results
    field_id: LCU_Foster
```

Configures the output storage location for processed welltest data.

- **reference_out_base_path (`str`)**: Path to save preprocessed welltest data (local or Azure).
- **field_id (`str`)**: Field identifier used to organize output files.

> **Note:** The path within storage locations is built as `base_path/field_id/subfolder` for input, and `base_path/field_id/11_job_preprocess_welltest/cleaned_welltest/` for output.

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - Raw welltest data files must be available at the configured input path.
   - A valid field mapping configuration must exist.

1. **Edit the YAML file** to match your field, data locations, and column mappings. Pay special attention to the column indices in `load_raw_welltest_op` as these depend on your file format.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   reference_storage:
     config:
       reference_base_path: az://reference
   reference_output_storage:
     config:
       reference_out_base_path: az://results
   ```

1. **Run the job** using one of the following methods:

   **Using the Dagster UI:**

   - Navigate to the Jobs section
   - Select `11_job_preprocess_welltest`
   - Click "Open Launchpad"
   - Paste your YAML configuration
   - Click "Launch Run"

   **Using the Dagster CLI:**

   ```bash
   dagster job execute -j job_preprocess_welltest -f flowanalyzer/definitions.py -c configs/jobs/reference/11_job_preprocess_welltest.yaml
   ```

______________________________________________________________________

## 4. Output

After successful execution, the job produces:

- **Welltest Data**: Cleaned, time-aligned welltest data saved in `reference_out_base_path/field_id/11_job_preprocess_welltest/cleaned_welltest/`

Output files are organized by well and separator names as defined in the field mapping configuration. The data is saved in Parquet format by default for optimal performance and compatibility with downstream processing.

The processed welltest data includes:

- Well name and separator assignments
- Start and end timestamps (both local and unix)
- Oil, water, and gas production volumes in standardized units
- Casing and tubing pressure measurements
- Data quality flags and metadata

______________________________________________________________________

## 5. Common Issues and Troubleshooting

**Issue:** Job fails with "No files found matching filter string"

- **Solution:** Verify that `filter_string` in `load_raw_welltest_op` matches your file naming convention. Check that files exist in the `reference_storage/subfolder` path.

**Issue:** Column mapping errors

- **Solution:** Verify the column indices in `load_raw_welltest_op` configuration. Remember that indices are 0-based (first column = 0). Open your Excel/CSV file and count columns to ensure correct mapping.

**Issue:** Time alignment produces empty results

- **Solution:** Ensure `start_time` and `stop_time` in `align_time_welltest_op` overlap with the actual test timestamps in your files. Check the `timezone` setting matches your data's timezone.

**Issue:** Field mapping errors

- **Solution:** Verify that your field mapping configuration file exists and contains valid entries for all wells and separators mentioned in your welltest data.

**Issue:** Unit conversion errors

- **Solution:** Ensure the units specified in the configuration (`oil_unit`, `gas_unit`, `water_unit`, etc.) match the actual units in your source data. Supported units include:
  - Oil/Water: `bbl` (barrels), `m3` (cubic meters)
  - Gas: `mcf` (thousand cubic feet), `mscf` (thousand standard cubic feet), `m3` (cubic meters)
  - Pressure: `psi` (pounds per square inch), `bar`, `kPa` (kilopascals)

______________________________________________________________________

## 6. Column Index Reference

When configuring `load_raw_welltest_op`, you need to specify which columns in your Excel/CSV file contain each piece of information. Here's a quick reference:

| Configuration Parameter   | What It Represents                        | Example Value |
| ------------------------- | ----------------------------------------- | ------------- |
| `well_name_column`        | Column containing well identifier         | `0`           |
| `separator_name_column`   | Column containing separator identifier    | `4`           |
| `start_time_column`       | Column containing test start timestamp    | `6`           |
| `end_time_column`         | Column containing test end timestamp      | `7`           |
| `oil_production_column`   | Column containing oil production volume   | `9`           |
| `water_production_column` | Column containing water production volume | `10`          |
| `gas_production_column`   | Column containing gas production volume   | `12`          |
| `casing_pressure_column`  | Column containing casing pressure         | `13`          |
| `tubing_pressure_column`  | Column containing tubing pressure         | `14`          |

Remember: Column indices are **0-based**, so the first column in your file is index `0`, the second is `1`, etc.

______________________________________________________________________

## 7. See Also

- [10_JOB_PREPROCESS_FIELD_PROCESS_DATA.md](10_JOB_PREPROCESS_FIELD_PROCESS_DATA.md) — Documentation for field process data preprocessing
- [Field Mapping Configuration](../../flowanalyzer/reference/FIELD_MAPPING.md) — Guide for configuring field mappings
- [AGENTS.md](../../../AGENTS.md) — General coding guidelines and conventions
