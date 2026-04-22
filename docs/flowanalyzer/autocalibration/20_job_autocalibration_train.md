# Dagster Job: 20_job_autocalibration_train

## 1. Description

This document describes how to run the Dagster job `20_job_autocalibration_train`. This job trains the autocalibration model (e.g., BayesianRidge or GaussianProcess from scikit-learn) using flow embeddings and reference data. The trained model and all associated parameters (normalization, aggregation, preprocessing, temperature correction, and outlier detection) are logged to MLflow. Once registered in MLflow, the model can be used for flow estimation on new fingerprint data via the `22_job_autocalibration_inference` job.

The reference data is provided by the `10_job_preprocess_field_process_data` job. For detailed configuration options, see the full setup guide in `docs/configs/jobs/autocalibration/20_JOB_AUTOCALIBRATION_TRAIN.md`.

## 2. Prerequisites

Before launching the `20_job_autocalibration_train` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `OUTPUT_DATA_LOCATION` environment variable as well as the `MLFLOW_...` variables. The `OUTPUT_DATA_LOCATION` variable specifies the base directory for the embedding inputs and experiment outputs. Default values can be taken from the `sample.env` file in the project root.
- **Embedding and reference data:**
  - Before running `20_job_autocalibration_train`, you need to run the `01_job_fingerprint_inference` job to generate embedding data and the `10_job_preprocess_field_process_data` job to generate reference data.

## 3. Configuration Options

The `20_job_autocalibration_train` job leverages several configurable ops. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/autocalibration/20_job_autocalibration_train.yaml` file.

Key configuration ops include:

- `collect_embedding_files_op` — Define time range and file filters for embedding data
- `load_embeddings_train_op` — Configure embedding loading options (features, temperature)
- `load_references_with_embedding_files_op` — Configure reference data loading and well filtering
- `filter_embedding_references_op` — Set up outlier removal and moving average filtering
- `fit_aggregation_parameters_op` — Configure temporal aggregation parameters
- `train_autocalibration_model_op` — Specify model type and hyperparameters

For detailed configuration options, see `docs/configs/jobs/autocalibration/20_JOB_AUTOCALIBRATION_TRAIN.md`.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each op.
1. **Using a YAML file:** Define the configurations in a YAML file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `20_job_autocalibration_train` job using the Dagster UI or the Dagster CLI.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `20_job_autocalibration_train` job in the list.
1. Click the "Open Launchpad" button to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j job_autocalibration_train -f flowanalyzer/definitions.py -c configs/jobs/autocalibration/20_job_autocalibration_train.yaml
   ```

## 5. Output

After successful execution, the job logs the following to MLflow:

- **Trained autocalibration model**: The fitted regression model
- **Normalization parameters**: Embedding and flow normalization parameters
- **Aggregation parameters**: Temporal aggregation configuration
- **Preprocessing parameters**: Feature selection and orthogonalization matrices
- **Temperature correction model**: Temperature correction coefficients
- **Outlier detection model**: Local Outlier Factor model for embedding outlier detection
- **Training metrics**: Model performance metrics on training data
