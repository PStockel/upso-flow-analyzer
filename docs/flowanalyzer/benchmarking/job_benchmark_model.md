# Dagster Job: job_benchmark_model

## 1. Description

The `job_benchmark_model` job is designed to execute the complete benchmarking pipeline for a
given model. It automates the process of loading prediction and ground truth data, converting the
data to a unit grid, calculating descriptive statistics, performing benchmarking analysis, and
generating plots to visualize the results. This job is essential for evaluating the performance of
flow prediction models against real-world data.

The output of this job is saved in the specified experiment location.

## 2. Prerequisites

Before launching the `job_benchmark_model` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Data Preparation:**
  - Place the prediction and ground truth data files at the location specified as `DATA_LOCATION` in a (new) subfolder `30_autocalibration`. Ensure the files are in a supported format (currently only CSV).
  - _example paths:_
  - `data/30_autocalibration/ground_truth.csv`
  - `data/30_autocalibration/prediction_model_test.csv`

## 3. Configuration Options

The `job_benchmark_model` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/benchmarking/job_model_benchmarking.yaml` file.

Here are the key configuration options:

- **`predictions`**:

  - `model_id` (str): Identifier for the model being benchmarked (Default: `model_test`).
  - `prediction_file` (str): Name of the prediction data file, can include `{model_id}` placeholder (Default: `prediction_{model_id}.csv`).
  - `prediction_col_names` (List[str]): List of column names in the prediction file (Default: `["Timestamp unix [s]", "Liquid flows [a.u.]", "Gas flows [a.u.]"]`).

- **`ground_truths`**:

  - `ground_truth_file` (str): Name of the ground truth data file (Default: `ground_truth.csv`).
  - `ground_truth_col_names` (List[str]): List of column names in the ground truth file (Default: `["Timestamp unix [s]", "Liquid flows [a.u.]", "Gas flows [a.u.]"]`).

- **`input_data_metadata`**:

  - This combines the configurations for `predictions` and `ground_truths`. This is a replica of the configurations for both assets, allowing you to set the metadata for the input data in one place.
  - It should include the same fields as `predictions` and `ground_truths` with the same values.

- **`unit_grid_assets`**:

  - `conversion_type` (str): Type of conversion to unit grid, either `interpolation` or `integration` (Default: `interpolation`).
  - `allowed_time_diff` (float): Allowed time difference between ground truth and prediction timestamps in seconds (Default: 60).
  - **Interpolation specific options (only used if conversion_type=interpolation):**
  - `delta_t_unit` (float): Sampling period of unit time in seconds (Default: 1).
  - `extrapolate` (bool): Whether to extrapolate the values outside the range of the input data (Default: `false`).
  - `kind` (str): Interpolation method used when `conversion_type` is `interpolation` (Default: `linear`).
  - **Integration specific options (only used if conversion_type=integration):**
  - `skip_first_elements` (bool): Skipping first elements on unit grid can improve accuracy (Default: `true`).

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `job_benchmark_model` job using the Dagster UI or the Dagster CLI.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `job_benchmark_model` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_benchmark_model -f flowanalyzer/definitions.py -c configs/jobs/benchmarking/job_model_benchmarking.yaml
   ```
