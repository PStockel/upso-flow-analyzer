# Dagster Job: job_preprocess_reference

## 1. Description

The `job_preprocess_reference` job is designed to execute the complete reference data ingestion pipeline. It automates the process of loading raw real-world reference data provided by customers, converting the data to dataframes, performing a series of preprocessing steps (normalize/filter/interpolate/group), and store the precessed data into desired format at specified experiment location.

## 2. Prerequisites

Before launching the `job_preprocess_reference` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Data Preparation:**
  - Place the raw reference data files at the location specified as `DATA_LOCATION` in a (new) subfolder `01_raw_reference/project_name`. Ensure the files are in a supported format (currently CSV and XLSX).
  - _example paths:_
  - `data/01_raw_reference/03_Continental_ND/Foster CTB 11.13.25.csv`

## 3. Configuration Options

The `job_preprocess_reference` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/preprocessing_reference/job_reference_preprocessing.yaml` file.

Here are the key configuration options:

- **`load_raw_params`**:

  - `file_path` (str): Path of input file relevant to the data/01_raw_reference directory.
  - `well_type` (str): Well type. (Default: `gaslift`).
  - `header` (List[int]): List of header rows in the raw file (Default: \`[0,]").
  - `connection_string` (str): String to establish the Blob storage connection (Default: `None`)
  - `column_groups` (Dict\[str, list[int]\]): Optional mapping of column groups for parsing the file into a dictionary of dataframes.

- **`standardize_params`**:

- **`filter_params`**:

- **`interpolate_params`**:

- **`group_params`**:

- **`save_processed_params`**:

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the job_preprocess_reference job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `job_preprocess_reference` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_preprocess_reference -f flowanalyzer/definitions.py -c configs/jobs/preprocessing_reference/job_reference_preprocessing.yaml
   ```

**Testing Dagster job from local:**

1. Run the following command:

```bash
  python flowanalyzer/preprocess_reference/run_reference_ingest.py
```
