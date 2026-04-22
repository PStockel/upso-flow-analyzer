# Dagster Job: 11_job_preprocess_welltest

## 1. Description

The `11_job_preprocess_welltest` job is designed to run the welltest data ingestion pipeline. It automates the workflow of loading raw welltest data from well production test reports, and applying time alignment and standardization.

Once processed, the data is stored in the desired output format at the specified location, ensuring consistency and reproducibility across workflows. This job is particularly useful for processing welltest reports independently from process data.

## 2. Prerequisites

Before launching the `11_job_preprocess_welltest` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `DATA_LOCATION` environment variable. This variable specifies the base directories for input data. The default value can be taken from the `sample.env` file in the project root.
- **Data Preparation:**
  - Place the raw welltest data files at the location specified in `reference_storage`. Ensure the files are in a supported format (CSV or XLSX).
  - Prepare a field mapping configuration file that maps well names to separator identifiers.
  - _example paths:_
    - `data/reference/LCU_Foster/welltest_report/WellTestReport.xlsx`

## 3. Configuration Options

The `11_job_preprocess_welltest` job leverages several configurable ops. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/reference/11_job_preprocess_welltest.yaml` file.

Here are the key configuration options:

- **`load_raw_welltest_op`**:

  - `file_extension` (str): Type of input file (xlsx or csv).
  - `filter_string` (str): Filters file names using the provided string.
  - `header` (list[int]): Row indices to use as column headers.
  - `well_name_column` (int): Column index for well name identifier.
  - `separator_name_column` (int): Column index for separator name identifier.
  - `start_time_column` (int): Column index for test start time.
  - `end_time_column` (int): Column index for test end time.
  - `oil_production_column` (int): Column index for oil production volume.
  - `oil_unit` (str): Unit of oil production (e.g., "bbl" for barrels).
  - `water_production_column` (int): Column index for water production volume.
  - `water_unit` (str): Unit of water production (e.g., "bbl").
  - `gas_production_column` (int): Column index for gas production volume.
  - `gas_unit` (str): Unit of gas production (e.g., "mcf" for thousand cubic feet).
  - `casing_pressure_column` (int): Column index for casing pressure (optional).
  - `casing_pressure_unit` (str): Unit of casing pressure (e.g., "psi").
  - `tubing_pressure_column` (int): Column index for tubing pressure (optional).
  - `tubing_pressure_unit` (str): Unit of tubing pressure (e.g., "psi").

- **`align_time_welltest_op`**:

  - `start_time` (str): Starting timestamp used to filter data (format: YYYY-MM-DD HH:MM:SS).
  - `stop_time` (str): End timestamp used to filter data.
  - `timezone` (str): Timezone of the dataset (e.g., "America/North_Dakota/Center", "UTC").

- **`reference_storage`**:

  - `field_id` (str): Field identifier.
  - `reference_base_path` (str): Input data path (local or Azure).
  - `subfolder` (str): Subfolder containing raw welltest files (e.g., "welltest_report").

- **`reference_output_storage`**:

  - `field_id` (str): Field identifier.
  - `reference_out_base_path` (str): Output data path.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each op.
1. **Using a YAML file:** Define the configurations in a YAML file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `11_job_preprocess_welltest` job using the Dagster UI, or from the Dagster CLI.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `11_job_preprocess_welltest` job in the list.
1. Click the "Open Launchpad" button to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_preprocess_welltest -f flowanalyzer/definitions.py -c configs/jobs/reference/11_job_preprocess_welltest.yaml
   ```

## 5. Output

After successful execution, the job produces:

- **Welltest Data**: Cleaned, time-aligned welltest data saved in `reference_out_base_path/field_id/11_job_preprocess_welltest/cleaned_welltest/`

The output files are organized by well and separator names as defined in the field mapping configuration. The data is saved in Parquet format by default for optimal performance.

## 6. Column Index Reference

When configuring `load_raw_welltest_op`, remember that column indices are **0-based** (first column = 0). Common welltest file structure:

| Column Index | Typical Content  |
| ------------ | ---------------- |
| 0            | Well Name        |
| 4            | Separator Name   |
| 6            | Test Start Time  |
| 7            | Test End Time    |
| 9            | Oil Production   |
| 10           | Water Production |
| 12           | Gas Production   |
| 13           | Casing Pressure  |
| 14           | Tubing Pressure  |

Verify your specific file format and adjust column indices accordingly.
