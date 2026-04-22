# Dagster Job: 10_job_preprocess_field_process_data

## 1. Description

The `10_job_preprocess_field_process_data` job is designed to run the full field process data ingestion pipeline. It automates the workflow of loading raw process data from field operations, extracting reference flow data, calculating welltest measurements, processing gaslift data, and applying a comprehensive series of preprocessing steps—including time alignment, standardization, flow calculation, and well assignment.

Once processed, the data is stored in the desired output format at the specified location, ensuring consistency and reproducibility across workflows. This job produces three primary outputs: cleaned reference data, welltest data, and gaslift data.

## 2. Prerequisites

Before launching the `10_job_preprocess_field_process_data` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `DATA_LOCATION` environment variable. This variable specifies the base directories for input data. The default value can be taken from the `sample.env` file in the project root.
- **Data Preparation:**
  - Place the raw process data files at the location specified in `reference_storage`. Ensure the files are in a supported format (CSV, XLSX, or Parquet).
  - Prepare a field mapping configuration file that maps sensor names to well names and separator identifiers.
  - _example paths:_
    - `data/reference/iot-da70-yu21jul2500061/DA70 Device/process_data.parquet`

## 3. Configuration Options

The `10_job_preprocess_field_process_data` job leverages several configurable ops. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/reference/10_job_preprocess_field_process_data.yaml` file.

Here are the key configuration options:

- **`load_raw_process_data_op`**:

  - `file_extension` (str): Type of input file (csv, xlsx, or parquet).
  - `filter_string` (str): Filters file names using the provided string.
  - `header` (list[int]): Row indices to use as column headers.
  - `start_time` (str): Starting timestamp for data filtering.
  - `stop_time` (str): End timestamp for data filtering.
  - `time_format` (str): Optional time format string for custom timestamp parsing.

- **`align_time_process_data_op`**:

  - `start_time` (str): Starting timestamp used to filter data.
  - `stop_time` (str): End timestamp used to filter data.
  - `timezone` (str): Timezone of the dataset (e.g., "UTC", "America/North_Dakota/Center").

- **`calculate_welltest_op`**:

  - `scheduling_type` (str): Type of scheduling used for welltest (e.g., "spidervalve", "manual").

- **`standardize_reference_op`**:

  - `apply_gas_standardization` (bool): Whether to apply gas volume standardization.
  - `remove_duplicate_timestamp_rows` (bool): Remove duplicate timestamp rows.
  - `remove_redundant_volume_rows` (bool): Remove redundant volume rows.

- **`standardize_gaslift_op`**:

  - `apply_gas_standardization` (bool): Whether to apply gas volume standardization.
  - `remove_duplicate_timestamp_rows` (bool): Remove duplicate timestamp rows.
  - `remove_redundant_volume_rows` (bool): Remove redundant volume rows.

- **`calculate_flow_op`**:

  - `max_interval_seconds` (int): Maximum time interval in seconds between measurements (default: 86400).
  - `min_interval_seconds` (int): Minimum time interval in seconds for flow calculations (default: 1).

- **`save_reference_output_op`**:

  - `file_extension` (str): Output file format (e.g., "parquet", "csv").

- **`save_gaslift_output_op`**:

  - `file_extension` (str): Output file format (e.g., "parquet", "csv").

- **`combine_and_save_welltest_output_op`**:

  - `file_extension` (str): Output file format (e.g., "parquet", "csv").

- **`reference_storage`**:

  - `field_id` (str): Field identifier.
  - `reference_base_path` (str): Input data path (local or Azure, e.g., "az://container-id").
  - `subfolder` (str): Subfolder containing raw files.
  - `account_name` (str): Azure storage account name (if using Azure).

- **`reference_output_storage`**:

  - `field_id` (str): Field identifier.
  - `reference_out_base_path` (str): Output data path.

- **`empty_processed`**:

  - `empty_processed` (bool): If true, removes previously processed files before running.

- **`set_configuration`**:

  - `save_as_sensor_config` (bool): If true, saves configuration as sensor config.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each op.
1. **Using a YAML file:** Define the configurations in a YAML file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `10_job_preprocess_field_process_data` job using the Dagster UI, or from the Dagster CLI.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `10_job_preprocess_field_process_data` job in the list.
1. Click the "Open Launchpad" button to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_preprocess_field_process_data -f flowanalyzer/definitions.py -c configs/jobs/reference/10_job_preprocess_field_process_data.yaml
   ```

## 5. Output

After successful execution, the job produces three types of processed data:

- **Reference Data**: Cleaned, time-aligned reference flow data saved in `reference_out_base_path/field_id/10_job_preprocess_field_process_data/cleaned_reference/`
- **Welltest Data**: Processed welltest data saved in `reference_out_base_path/field_id/10_job_preprocess_field_process_data/cleaned_welltest/`
- **Gaslift Data**: Processed gaslift data saved in `reference_out_base_path/field_id/10_job_preprocess_field_process_data/cleaned_gaslift/`

All output files are saved in the configured file format (typically Parquet for optimal performance).
