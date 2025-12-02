# Dagster Job: 52_job_register_pretrained_backbone

## 1. Description

The `52_job_register_pretrained_backbone` job is designed to register a pretrained backbone encoder model, e.g. ResNet or ViT, to mlfflow for the fingerprint pipeline.

## 2. Prerequisites

Before launching the `52_job_register_pretrained_backbone` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed. (Refer to the DEV_ENV_SETUP.md for setting up the development environment.)
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION` and `DATASET_LOCATION` environment variables as well as the `ML_FLOW...` variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.

## 3. Configuration Options

The `52_job_register_pretrained_backbone` job leverages several configurable assets. These configurations can be set in the Dagster UI when launching the job or defined in a `configs/jobs/backbone/52_job_register_pretrained_backbone.yaml` file.

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `52_job_register_pretrained_backbone` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `52_job_register_pretrained_backbone` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 52_job_register_pretrained_backbone -f flowanalyzer/definitions.py -c configs/jobs/backbone/52_job_register_pretrained_backbone.yaml
   ```
