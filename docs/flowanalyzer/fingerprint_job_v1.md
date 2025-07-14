# Running the `job_fingerprint` Job

This document describes how to run the Dagster job `job_fingerprint`. This job processes EMAT sensor data to calculate the fingerprint for subsequent applications (e.g. Autocalibration).

## Prerequisites

Before running `job_fingerprint`, you need to execute two prerequisite jobs in the following order:

1. `job_preprocessing_train` - Trains the normalization parameters for subsequent inference runs based input EMAT sensor data
1. `job_postprocessing_train` - Trains the postprocessing parameters for subsequent inference runs based input EMAT sensor data. Current normalization parameters are used.

## Execution Steps

### Using the Command Line Interface

Execute the jobs in the following sequence:

```bash
# Step 1: Run the preprocessing training job
dagster job execute -f flowanalyzer/definitions.py -n job_preprocessing_train
 
# Step 2: Run the postprocessing training job
dagster job execute -f flowanalyzer/definitions.py -n job_postprocessing_train
 
# Step 3: Run the fingerprint job
dagster job execute -f flowanalyzer/definitions.py -n job_fingerprint
```

### Using the Dagit UI

Alternatively, you can use the Dagit web interface:

1. Start the Dagit server:

   ```bash
   dagster dev -f flowanalyzer/definitions.py
   ```

1. Open your web browser and navigate to `http://localhost:3000`

1. In the Dagit UI:

   - First, locate and run `job_preprocessing_train`
   - After completion, run `job_postprocessing_train`
   - Finally, run `job_fingerprint`

## Job Details

The `job_fingerprint` job includes assets from the following groups:

- preprocessing
- normalization_inference
- fingerprint
- postprocessing_inference
