# Dagster Sensor: postprocessing_train_sensor

## 1. Description

In the current setup, the amount of data that can be processed with one pipeline run is limited by the mashines RAM, meaning only a few hours can be processed with one run. The `postprocessing_train_sensor` sensor is designed to automate the fingerprint inference for larger datasets as well as for incoming new measurements. A detailed description of the corresponding pipeline automation can be found on the loop page (Flow Performance Analytics/Documentation of Frameworks/Work packages/Fingerprint/Pipeline).

## 2. Prerequisites

Before activating the sensor `postprocessing_train` sensor, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed (Define the `INPUT_DATA_LOCATION` and `OUTPUT_DATA_LOCATION` environment variables according to your setup.) or you use the rose-nxt Upstream-Optimization instance working on the kubernetes cluster.
- **Normalization Parameters:**
  - Run the `00_job_preprocess_train` job or activate the correpsonding sensor (see preprcoess_train_sensor.md) to create the normalization parameters required to run the `02_job_postprocessing_train` job.
- **Encoder & Decoder Weights:**
  - Run the `01_job_encoder_train` job to save the model weights required to run the `02_job_postprocessing_train` job.

## 3. Configuration Options

- Set the paremeters in the `02_job_postprocessing_train` to the desired values (values have to aligned with the values used for training preprocessing and training the encoder). Here, especially start and stop time are of interest to enable the processing of a specific larger time period. The time values values can vary from the other configurations.
- If all parameters are set to the desired values, the parameter `set_configuration` can be set to true and the assets can be materialized. Note, that the pipeline will fail after the `load_emat_sensor_files` asset. This is a desired behavior. The configuration is still saved as long as the asset `saved_sensor_configuration` was materialized without issues. The configuration sued for the sensor is saved ìn the file `OUTPUT_STORAGE`/`sensor_configurations`/`02_job_postprocessing_train.yaml`.
- If all data in the defined time period should be processed again and not only data that was never processed before, the eparameter `empty_processed` can also be set to true, before materializing the `002_job_postprocessing_train` job. The list of prcoessed files, whcih would be emptied by setting `empty_processed`, is located at `OUTPUT_STORAGE`/`02_job_postprocessing_train`/`processed_files.json`.

## 4. How to Activate the sensor

You can activate the `postprocessing_train_sensor` sensor using the Dagster UI on the automation page.
