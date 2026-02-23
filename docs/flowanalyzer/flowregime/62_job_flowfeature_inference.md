# Dagster Job: 62_job_flowfeature_inference

## 1. Description

The `62_job_flowfeature_inference` job is designed to run the inference of the flow feature pipeline. The job loads the model from MLFlow. In general, the flow feature analysis is based on evaluating the direct signals (intermediate results) that are generated from the datahandler. The direct signals contain valuable information because they are greatly affected by the liquid level in the pipe. A full description of the feature calculators can be found on the Loop page (Flow Performance Analytics/Miscellaneous/Flow Regime Stability Analysis).

## 2. Prerequisites

Before launching the `62_job_flowfeature_inference` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION`, `OUTPUT_DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables as well as the `ML_FLOW...` variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Parameters and Model:**
  - Run the `61_job_flowfeature_fitting` job to fit the parameters required to run the `62_job_flowfeature_inference` job. The parameters depend on the chosen features that shall be extracted with the model. Furthermore, the model must be logged and registered in MLFlow.

## 3. Configuration Options

The `62_job_flowfeature_inference` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/flowregime/62_job_flowfeature_inference.yaml` file.

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `62_job_flowfeature_inference` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `62_job_flowfeature_inference` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 62_job_flowfeature_inference -f flowanalyzer/definitions.py -c configs/jobs/flowregime/62_job_flowfeature_inference.yaml
   ```
