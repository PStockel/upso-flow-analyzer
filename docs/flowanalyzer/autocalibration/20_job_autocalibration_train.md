# Dagster Job: 20_job_autocalibration_train

## 1. Description

This document describes how to run the Dagster job `20_job_autocalibration_train`. This job fits the autocalibration model, e.g. BayesianRideModel or GaussianProcess from sklearn framework, to fingerprint and reference data. The trained model is uploaded to mlflow, where it must be registered; the registered model can then be used to predict flow values if new fingerprint data is available (see `22_job_autocalibration_inference` job). The reference data is provided by the `10_job_preprocess_reference` job. A full description of the corresponding assets can be found in the Loop page (Flow Performance Analytics/Documentation of Frameworks/Work packages/Auto-Calibration/Pipeline).

## 2. Prerequisites

Before launching the `20_job_autocalibration_train` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `OUTPUT_DATA_LOCATION` environment variable as well as the `ML_FLOW...` variables. This `OUTPUT_DATA_LOCATION` variable specifies the base directory for the fingerprint inputs and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Fingerprint and reference data:**
  - Before running `20_job_autocalibration_train`, you need to run `01_fingerprint_inference` job to generate fingerprint data and the `10_job_preprocess_reference` job to generate reference data.

## 3. Configuration Options

The `20_job_autocalibration_train` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/autocalibration/20_job_autocalibration_train.yaml` file.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `20_job_autocalibration_train` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `20_job_autocalibration_train` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 20_job_autocalibration_train -f flowanalyzer/definitions.py -c configs/jobs/autocalibration/20_job_autocalibration_train.yaml
   ```
