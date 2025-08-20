# Dagster Sensor: inference_sensor

## 1. Description

In the current setup, the amount of data that can be processed with one pipeline run is limited by the mashines RAM, meaning only a few hours can be processed with one run. The `inference_sensor` sensor is designed to automate the fingerprint inference for larger datasets as well as for incoming new measurements. A detailed description of the corresponding pipeline automation can be found on the loop page (Flow Performance Analytics/Documentation of Frameworks/Work packages/Fingerprint/Pipeline).

## 2. Prerequisites

Before activating the sensor `inference_sensor` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed (Define the `INPUT_DATA_LOCATION` and `OUTPUT_DATA_LOCATION` environment variables according to your setup.) or you use the rose-nxt Upstream-Optimization instance working on the kubernetes cluster.
- **Normalization Parameters:**
  - Run the `00_job_preprocess_train` job or activate the correpsonding sensor (see preprcoess_train_sensor.md) to create the normalization parameters required to run the `03_job_inference` job.
- **Encoder & Decoder Weights:**
  - Run the `01_job_encoder_train` job to save the model weights required to run the `03_job_inference` job.
- **Postprocessing Parameters:**
  - Run the `02_job_postprocessing_train` job or activate the correpsonding sensor (see postprocess_train_sensor.md) to create the postprocessing parameters required to run the `03_job_inference` job.

## 3. Configuration Options

- Set the paremeters in the `03_job_inference` to the desired values (values have to aligned with the values used for training preprocessing, training the encoder and training the postprocessing). Here, especially start and stop time are of interest to enable the processing of a specific larger time period. The time values values can vary from the other configurations.
- If all parameters are set to the desired values, the parameter `set_configuration` can be set to true and the assets can be materialized. Note, that the pipeline will fail after the `load_emat_sensor_files` asset. This is a desired behavior. The configuration is still saved as long as the asset `saved_sensor_configuration` was materialized without issues. The configuration sued for the sensor is saved ìn the file `OUTPUT_STORAGE`/`sensor_configurations`/`03_job_inference.yaml`.
- If all data in the defined time period should be processed again and not only data that was never processed before, the eparameter `empty_processed` can also be set to true, before materializing the `03_job_inference` job. The list of prcoessed files, whcih would be emptied by setting `empty_processed`, is located at `OUTPUT_STORAGE`/\`\`03_job_inference.yaml\`.

1. **Using the Dagster UI:** When launching the job, the Dagster UI allows you to provide a YAML configuration for each asset.
1. **Using `dagster.yaml`:** Define the configurations in a `dagster.yaml` file in your project. Dagster will automatically load these configurations when the job is executed.

## 4. How to Launch the Job

You can launch the `03_job_inference` job using the Dagster UI, the Dagster CLI, or directly from the terminal.

**Using the Dagster UI:**

1. Open the Dagster UI in your web browser (local: `dagster dev -f flowanalyzer/definitions.py`).
1. Navigate to the "Jobs" section.
1. Find the `03_job_inference` job in the list.
1. Click the "Open Launchpad" button as an option of "Materialize all" to open the launchpad for the job.
1. Provide the necessary configurations in the YAML editor.
1. Click the "Launch Run" button to start the job.

**Using the Dagster CLI:**

1. Open a terminal and navigate to your Dagster project directory.

1. Run the following command:

   ```bash
   dagster job execute -j 03_job_inference -f flowanalyzer/definitions.py -c configs/jobs/inference/03_job_inference.yaml
   ```
