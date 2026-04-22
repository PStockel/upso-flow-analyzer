# Dagster Job: 21_job_autocalibration_test

## 1. Description

This document describes how to run the Dagster job `21_job_autocalibration_test`. This job evaluates a trained autocalibration model by loading embeddings and reference flow data, processing them through the full inference pipeline, estimating flows, and comparing estimations against reference data using a train/test split. Performance metrics (correlation, p-value, RMSE, MAE, R²) are computed and logged to MLflow.

The model must be registered in MLflow before running this job. Reference data is provided by the `10_job_preprocess_field_process_data` job. For detailed configuration options, see the full setup guide in `docs/configs/jobs/autocalibration/21_JOB_AUTOCALIBRATION_TEST.md`.

## 2. Prerequisites

Before launching the `21_job_autocalibration_test` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `OUTPUT_DATA_LOCATION` environment variable as well as the `MLFLOW_...` variables. The `OUTPUT_DATA_LOCATION` variable specifies the base directory for the embedding inputs and experiment outputs. Default values can be taken from the `sample.env` file in the project root.
- **Embedding, reference data, and trained model:**
  - You need to specify the autocalibration model by setting the run_id, the version of a registered model, or its alias in the configuration.
  - Reference data for evaluating the flow predictions must be available from the `10_job_preprocess_field_process_data` job.
  - Embedding data must be available from the `01_job_fingerprint_inference` job.

## 3. Configuration Options

The `21_job_autocalibration_test` job leverages several configurable ops. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/autocalibration/21_job_autocalibration_test.yaml` file.

Key configuration ops include:

- `collect_embedding_files_op` — Define time range and file filters for embedding data
- `load_references_with_embedding_files_op` — Configure reference data loading and well filtering
- `filter_embedding_references_op` — Set up outlier removal and moving average filtering
- `load_autocalibration_models_op` — Specify which trained model to load (run_id, version, or alias)
- `aggregate_embeddings_inference_op` — Configure temporal aggregation for testing
- `evaluate_autocalibration_op` — Set train/test split date for evaluation

For detailed configuration options, see `docs/configs/jobs/autocalibration/21_JOB_AUTOCALIBRATION_TEST.md`.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each op.
1. **Using a YAML file:** Define the configurations in a YAML file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `21_job_autocalibration_test` job using the Dagster UI or the Dagster CLI.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `21_job_autocalibration_test` job in the list.
1. Click the "Open Launchpad" button to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_autocalibration_test -f flowanalyzer/definitions.py -c configs/jobs/autocalibration/21_job_autocalibration_test.yaml
   ```

## 5. Output

After successful execution, the job logs the following to MLflow:

- **Evaluation metrics**: Correlation, p-value, RMSE, MAE, R² for both training and test sets
- **Performance plots**: Scatter plots, residual plots, and time series comparisons
- **Aggregated flow estimations**: Flow estimations aggregated to match reference timestamps
- **Test results**: Detailed comparison between estimated and reference flows
