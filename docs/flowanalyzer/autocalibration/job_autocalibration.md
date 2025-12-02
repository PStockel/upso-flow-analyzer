# Running the `job_autocalibration` Job

This document describes how to run the Dagster job `job_autocalibration`. This job processes fingerprint data to calculate flows. The autocalibration is trained using the reference data provided by the preprocess_reference pipeline

## Prerequisites

Before running `job_autocalibration`, you need to run `job_autocalibration_train`, which fits the preprocessing and normalization parameters as well as the autocalibration model for subsequent inference runs based on reference data and fingerprint data in an defined training section.
The quality of the trained model can be assessed by running `job_autocalibration_test` with on a test section.

## Execution Steps

### Using the Command Line Interface

Execute the jobs in the following sequence:

```bash
# Run the autocalibration training job
dagster job execute -f flowanalyzer/definitions.py -n job_autocalibration_train
 
# Run the autocalibration evaluation
dagster job execute -f flowanalyzer/definitions.py -n job_autocalibration_test
 
# Run the autocalibration job
dagster job execute -f flowanalyzer/definitions.py -n job_autocalibration
```

### Using the Dagit UI

Alternatively, you can use the Dagit web interface:

1. Start the Dagit server:

   ```bash
   dagster dev -f flowanalyzer/definitions.py
   ```

1. Open your web browser and navigate to `http://localhost:3000`

1. In the Dagit UI:

   - locate and run `job_autocalibration_train`
   - After completion, you can run `job_autocalibration_test` or directly use the inference pipeline `job_autocalibration`

## Job Details

The `job_autocalibration` job includes assets from the following groups:

- load_embeddings
- autocalibration

while the job `job_autocalibration_train` includes assets from

- load_embeddings
- autocalibration
- autocalibration_train

and the job `job_autocalibration_test` from

- load_embeddings
- autocalibration
- autocalibration_eval
