# Dagster Job: 04_job_model_benchmarking

## 1. Description

The `04_job_model_benchmarking` job is designed to assess the quality of the fingerprint from the fingerprint pipeline. A full description of the corresponding assets can be found in the Loop page (Flow Performance Analytics/Documentation of Frameworks/Work packages/Fingerprint/Fingerprint Quality Measures). This job contains the loading of embedding and reference data, benchmarking algorithms, and saving of the results in form of hdf5 and png files..

## 2. Prerequisites

Before launching the `04_job_model_benchmarking` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION`, `OUTPUT_DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.

## 3. Configuration Options

The `04_job_model_benchmarking` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/benchmarking/04_job_model_benchmarking.yaml` file.

Here are the key configuration options:

- **`model_benchmark`**:
  - `allowed_delta` (float): The job checks whether embedding and reference data are aligned within allowed_delta in seconds
  - `standardize_pca` (bool): Flag whether the embeddings are normalized before the PCA.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `04_job_model_benchmarking` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `04_job_model_benchmarking` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 04_job_model_benchmarking -f flowanalyzer/definitions.py -c configs/jobs/benchmarking/04_job_model_benchmarking.yaml
   ```
