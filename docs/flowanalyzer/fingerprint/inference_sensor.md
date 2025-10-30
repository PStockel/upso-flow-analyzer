# Dagster Sensor: fingerprint_inference_sensor

## 1. Description

In the current setup, the amount of data that can be processed with one pipeline run is limited by the mashines RAM, meaning only a few hours can be processed with one run. The `fingerprint_inference_sensor` sensor as well as the `fingerprint_update_sensor` sensor are designed to automate the fingerprint inference for larger datasets as well as for incoming new measurements. A detailed description of the corresponding pipeline automation can be found on the loop page (Flow Performance Analytics/Documentation of Frameworks/Work packages/Fingerprint/Pipeline).

## 2. Prerequisites

Before activating the sensor `fingerprint_inference_sensor` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed (Define the `INPUT_DATA_LOCATION` and `OUTPUT_DATA_LOCATION` environment variables according to your setup.) or you use the rosen-nxt Upstream-Optimization instance working on the kubernetes cluster.
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION`, `OUTPUT_DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables as well as the `ML_FLOW...` variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Parameters and Model:**
  - Run the `00_job_fingerprint_fitting` job to create the normalization parameters, load the encoder backbone and calculate the postprocessing parameters required to run the `01_job_fingerprint_inference` job.

## 3. Configuration Options

- Set the paremeters in the `01_job_fingerprint_inference` to the desired values (values have to aligned with the values used for training preprocessing, training the encoder and training the postprocessing). Here, especially start and stop time are of interest to enable the processing of a specific larger time period. The time values values can vary from the other configurations.
- If all parameters are set to the desired values, the parameter `set_configuration` can be set to true and the assets can be materialized. Note, that the pipeline will fail after the `load_emat_sensor_files` asset. This is a desired behavior. The configuration is still saved as long as the asset `saved_sensor_configuration` was materialized without issues. The configuration sued for the sensor is saved ìn the file `OUTPUT_STORAGE`/`sensor_configurations`/`03_job_inference.yaml`.
- If all data in the defined time period should be processed again and not only data that was never processed before, the eparameter `empty_processed` can also be set to true, before materializing the `01_job_fingerprint_inference` job. The list of prcoessed files, which would be emptied by setting `empty_processed`, is located at `OUTPUT_STORAGE`/`01_job_fingerprint_inference.yaml`.

## 4. How to Launch the Sensor

Go to the `Automation` subpage and activate the `fingeprint_sensor` or the `fingerprint_update_sensor`.
