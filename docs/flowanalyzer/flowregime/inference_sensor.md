# Dagster Sensor: flowfeature_inference_sensor

## 1. Description

In the current setup, the amount of data that can be processed with one pipeline run is limited by the machines RAM, meaning only a few hours can be processed with one run. The `flowfeature_inference_sensor` sensor is designed to automate the flow feature inference for larger datasets as well as for incoming new measurements. A detailed description of the corresponding pipeline automation can be found on the loop page (Flow Performance Analytics/Miscellaneous/Flow Regime Stability Analysis).

## 2. Prerequisites

Before activating the sensor `flowfeature_inference_sensor` job, ensure the following steps are completed:

- **(Project Setup:)**
  - Ensure you have a working project environment with Dagster installed (Define the `INPUT_DATA_LOCATION` and `OUTPUT_DATA_LOCATION` environment variables according to your setup.) or you use the rosen-nxt Upstream-Optimization instance working on the kubernetes cluster.
- **Environment Setup:**
  - Define the `INPUT_DATA_LOCATION`, `OUTPUT_DATA_LOCATION` and `EXPERIMENT_LOCATION` environment variables as well as the `ML_FLOW...` variables. These variables specify the base directories for input data and experiment outputs, respectively. Default values can be taken from the `sample.env` file in the project root.
- **Parameters and Model:**
  - Run the `61_job_flowfeature_fitting` job to fit the parameters required to run the `62_job_flowfeature_inference` job. The parameters depend on the chosen features that shall be extracted with the model. Furthermore, the model must be logged and registered in MLFlow.

## 3. Configuration Options

- Set the paremeters in the `62_job_flowfeature_inference` to the desired values in the Dagster launchpad. Here, especially start and stop time are of interest to enable the processing of a specific larger time period. The time values values can vary from the other configurations.
- If all parameters are set to the desired values, the parameter `set_configuration` must be set to true and the assets can be materialized. The configuration suited for the sensor is then saved ìn the file `OUTPUT_STORAGE`/`sensor_configurations`/`62_job_flowfeature_inference.yaml`.
- If all data in the defined time period should be processed again and not only data that was never processed before, the parameter `empty_processed` can also be set to true, before materializing the `62_job_flowfeature_inference` job. The list of prcoessed files, which would be emptied by setting `empty_processed`, is located at `OUTPUT_STORAGE`/`62_job_flowfeature_inference.yaml`.

## 4. How to Launch the Sensor

Go to the `Automation` subpage and activate the `flowfeature_inference_sensor`.
