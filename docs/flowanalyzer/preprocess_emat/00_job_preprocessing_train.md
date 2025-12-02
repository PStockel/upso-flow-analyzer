# Dagster Job: 00_job_preprocess_train

## 1. Description

The `00_job_preprocess_train` job is designed to train the normalization parameters of the preprocessing pipeline. A full description of the corresponding assets can be found in the Loop page (Flow Performance Analytics/Documentation of Frameworks/Work packages/Fingerprint/Pipeline). The job contains the data loading, cleaning, sampling and normalization.

## 2. Prerequisites

Before launching the `00_job_preprocess_train` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION`, `OUTPUT_DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.

## 3. Configuration Options

The `00_job_preprocess_train` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/train/00_job_preprocess_train.yaml` file.

Here are the key configuration options:

- **`load_emat_sensor_files`**:
  - `start_time` (str): Start time as labelled in .hdf5 file name in the format YYYY-MM-DD hh:mm:ss.
  - `stop_time` (str): Stop time as labelled in .hdf5 file name in the format YYYY-MM-DD hh:mm:ss.
  - `filter_string` (str): String to filter file names.
  - `measurements_to_load` (list[str]): List of strings, e.g., "04F_04F_01" (Sensor 04, F, first measurement)
- **`emat_sensor_data_cleaned`**:
  - `interpolate` (bool): Flag if corrupted B-scan entries are interpolated.
  - `interpolation_type` (str): Type of applied interpolation.
- **`emat_sensor_data_sampled`**:
  - `a_scan_stride` (int): Stride in A-scan direction.
  - `ascan_start` (int): Start index where A-scan is cropped.
  - `ascan_stop` (int): Stop index where A-scan is cropped.
  - `num_of_partitions` (int): Number of B-scan subsamples. B-scan size must be divisible by number_of_partitions
  - `save` (bool): Flag if resampled B-scans are saved.
- **`normalization_parameters`**:
  - `reset_parameters` (bool): Flag if normalization parameters are resetted.
  - `window_size` (int): Window size for exponential-moving-average.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `00_job_preprocess_train` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `00_job_preprocess_train` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 00_job_preprocess_train -f flowanalyzer/definitions.py -c configs/jobs/train/00_job_preprocess_train.yaml
   ```
