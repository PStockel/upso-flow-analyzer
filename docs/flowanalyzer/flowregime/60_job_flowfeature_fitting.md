# Dagster Job: 60_job_flowfeature_fitting

## 1. Description

The `60_job_flowfeature_fitting` job is designed to fit the flow feature model. The flow feature model contains several submodules, labelled as 'calculators' that can predict the individual flow features. Examples are 'LiquidCoverageCalculator' and 'FlowStabilityCalculator' classes. As a consequence, also these submodules are fitted in the job. In general, the flow feature analysis is based on evaluating the direct signals (intermediate results) that are generated from the datahandler. The direct signals contain valuable information because they are greatly affected by the liquid level in the pipe. A full description of the methods and feature calculators can be found on the Loop page (Flow Performance Analytics/Miscellaneous/Flow Regime Stability Analysis). All parameters, i.e. model itself and all calculators, are logged afterwards to MLFlow.

## 2. Prerequisites

Before launching the `60_job_flowfeature_fitting` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION`, `OUTPUT_DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables as well as the `ML_FLOW...` variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Intermediate Data:**
  - Make sure the intermediate data, i.e., direct signals, has been processed accordingly and stored in the corresponding `INPUT_DATA_LOCATION`.

## 3. Configuration Options

The `60_job_flowfeature_fitting` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/flowregime/60_job_flowfeature_fitting.yaml` file.

To set these configurations:

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `60_job_flowfeature_fitting` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `60_job_flowfeature_fitting` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 60_job_flowfeature_fitting -f flowanalyzer/definitions.py -c configs/jobs/flowregime/60_job_flowfeature_fitting.yaml
   ```
