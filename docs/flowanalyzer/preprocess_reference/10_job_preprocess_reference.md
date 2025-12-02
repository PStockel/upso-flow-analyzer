# Dagster Job: 10_job_preprocess_reference

## 1. Description

The `10_job_preprocess_reference` job is designed to run the full reference data ingestion pipeline. It automates the workflow of loading raw reference data provided by customers, organizing it into structured dataframes (oil, gas, water), and applying a series of preprocessing steps—including standardization, filtering, flow calculation, and grouping.

Once processed, the data is stored in the desired output format at the specified experiment location, ensuring consistency and reproducibility across workflows.

## 2. Prerequisites

Before launching the `10_job_preprocess_reference` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Data Preparation:**
  - Place the raw reference data files at the location specified as `DATA_LOCATION` in a (new) subfolder `separator_name/project_name`. Ensure the files are in a supported format (currently CSV and XLSX).
  - _example paths:_
  - `data/reference/default_separator/03_Continental_ND/Foster CTB 11.13.25.csv`

## 3. Configuration Options

The `10_job_preprocess_reference` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/preprocess_reference/10_job_reference_preprocessing.yaml` file.

Here are the key configuration options:

- **`reference_raw`**:

  - `file_extension` (str): Type of input file (currently CSV and XLSX).
  - `filter_string` (str): Filters file names using the provided string.
  - `gas_data_column` (int): Column number of gas data.
  - `gas_time_column` (int): Column number of timestamp.
  - `gas_unit` (str): Unit of gas data (eg. "mscf" [1000 * cubic feet], "m3" [cubic meter]).
  - `oil_data_column` (int): Column number of oil data.
  - `oil_time_column` (int): Column number of timestamp.
  - `oil_unit` (str): Unit of oil data (eg. "bbl" [barrel of oil ~ 0.159m3], "m3").
  - `water_data_column` (int): Column number of water data.
  - `water_time_column` (int): Column number of timestamp.
  - `water_unit` (str): Unit of water data (eg. "m3").

- **`reference_time_aligned`**:

  - `start_time` (str): Starting timestamp used to filter data.
  - `stop_time` (str): End timestamp used to filter data.
  - `timezone` (str): Timezone of the dataset.

- **`reference_storage`**:

  - `experiment_id` (str): Project name.
  - `reference_base_path` (str): Input data path.
  - `separator_id` (str): Separator name.

- **`reference_output_storage`**:

  - `experiment_id` (str): Project name.
  - `reference_base_path` (str): Output data path.
  - `separator_id` (str): Separator name.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `10_job_preprocess_reference` job using the Dagster UI, or from the Dagster CLI.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `10_job_preprocess_reference` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_preprocess_reference -f flowanalyzer/definitions.py -c configs/jobs/preprocessing_reference/example_reference_preprocessing.yaml
   ```
