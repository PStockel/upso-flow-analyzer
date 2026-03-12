# Job Setup Guide: Fingerprint Model ONNX Export

This guide explains how to configure and run the **fingerprint model ONNX export job** using the provided YAML configuration file. It also gives an overview of additional configuration options for customizing your workflow.

This job exports a registered fingerprint model to ONNX format for deployment. The pipeline loads the model, prepares test data, exports both encoder and decoder to ONNX, benchmarks PyTorch vs ONNX performance, and validates that ONNX outputs match PyTorch outputs within tolerance. The encoder and decoder branches run in parallel where possible, and decoder operations can be conditionally skipped.

**Job Dependencies:**
Before running this job, ensure the following prerequisites are met:

- A fitted fingerprint model must be available in MLflow (produced by `00_job_fingerprint_fitting`).
- Raw EMAT sensor data files for validation must be available in the configured `emat_input_storage`.

______________________________________________________________________

## 1. Overview

The job is defined in `90_job_model_to_onnx_conversion.yaml` and orchestrates 15 ops across 4 stages:

**Stage 1: Setup & Data Preparation**

1. `collect_sensor_files_op` — Collect EMAT sensor files for validation data
1. `load_fingerprint_model_op` — Load the fingerprint model from MLflow
1. `create_export_directory_op` — Create the export directory structure
1. `extract_model_routines_op` — Extract model preprocessing routines (normalization, channeling)
1. `extract_model_parameters_op` — Extract model parameters (normalization params, config)
1. `prepare_channeled_bscans_op` — Prepare channeled B-scan data for export validation
1. `prepare_export_data_op` — Generate PyTorch reference data (embeddings, reconstructions) for validation

**Stage 2: ONNX Export**
8\. `export_encoder_to_onnx_op` — Export encoder to ONNX format
9\. `export_decoder_to_onnx_op` — Export decoder to ONNX format (conditionally skipped)

**Stage 3: Benchmarking**
10\. `benchmark_encoder_op` — Benchmark PyTorch vs ONNX encoder performance
11\. `benchmark_decoder_op` — Benchmark PyTorch vs ONNX decoder performance (conditionally skipped)

**Stage 4: Validation**
12\. `compute_onnx_embeddings_op` — Compute embeddings using ONNX encoder
13\. `validate_embeddings_op` — Validate ONNX embeddings against PyTorch reference
14\. `reconstruct_bscans_op` — Reconstruct B-scans using ONNX decoder (conditionally skipped)
15\. `validate_reconstructed_bscans_op` — Validate ONNX reconstructions against PyTorch reference (conditionally skipped)

> **Note:** Decoder ops (stages 2–4) are conditionally skipped when `skip_decoder_export` is `true`. This is the current default for fingerprint models that use additional decoder inputs beyond the encoder embedding.

______________________________________________________________________

## 2. YAML Configuration Structure

### **ops**

Defines the operations and their parameters.

#### **load_fingerprint_model_op**

```yaml
load_fingerprint_model_op:
  config:
    alias: ''
    registered_model_name: fp-pretrainedresnet-Ptn0006-LCU_Foster_Separator_801
    run_id: ''
    version: 5
```

Configures which fingerprint model to load from MLflow for export.

- **registered_model_name (`str`)**: Name of the registered model in MLflow.
- **alias (`str`)**: Model alias to load. Empty string means alias is not used.
- **version (`int`)**: Model version number to export.
- **run_id (`str`)**: Specific MLflow run ID. When non-empty, loads the model from that exact run.

#### **collect_sensor_files_op**

```yaml
collect_sensor_files_op:
  config:
    file_extension: .hdf5
    filter_string: mux_config
    start_time: 2025-09-15 00:00:00
    stop_time: 2025-09-15 00:10:00
```

Configures which EMAT sensor files to collect for export validation. A small time window is sufficient since only a few files are needed for benchmarking and validation.

- **start_time (`str`)**: Start of the time window (format: `%Y-%m-%d %H:%M:%S`).
- **stop_time (`str`)**: End of the time window.
- **filter_string (`str`)**: Pattern to match within filenames (e.g., `mux_config`).
- **file_extension (`str`)**: File type to load (e.g., `.hdf5`).

#### **prepare_channeled_bscans_op**

```yaml
prepare_channeled_bscans_op:
  config:
    batch_size: 5
```

Configures batch processing for B-scan data preparation.

- **batch_size (`int`)**: Number of sensor files to process in each batch for preparing channeled B-scans.

#### **prepare_export_data_op**

```yaml
prepare_export_data_op:
  config:
    skip_decoder_export: True
```

Configures what to export. Controls whether decoder operations are included.

- **skip_decoder_export (`bool`)**: Whether to skip decoder export. Set to `true` for models with non-standard decoder inputs (current default). Set to `false` to include full encoder + decoder export.

#### **validate_embeddings_op**

```yaml
validate_embeddings_op:
  config:
    absolute_tolerance: 0.005
```

Configures the tolerance for validating ONNX embeddings against PyTorch reference values.

- **absolute_tolerance (`float`)**: Maximum allowable absolute difference between PyTorch and ONNX embedding values.

#### **benchmark_encoder_op**

```yaml
benchmark_encoder_op:
  config:
    batch_dimension_count: 4
    min_4d_dimensions: 4
    min_spatial_dimensions: 3
```

Configures the encoder benchmarking arena for PyTorch vs ONNX performance comparison.

- **batch_dimension_count (`int`)**: Number of batch dimension variants to test during benchmarking.
- **min_4d_dimensions (`int`)**: Minimum number of 4D dimension variants to benchmark.
- **min_spatial_dimensions (`int`)**: Minimum number of spatial dimension variants to benchmark.

#### **benchmark_decoder_op**

```yaml
benchmark_decoder_op:
  config:
    batch_dimension_count: 4
    min_4d_dimensions: 4
    min_spatial_dimensions: 3
```

Configures the decoder benchmarking arena (same parameters as encoder). Only runs when `skip_decoder_export` is `false`.

- **batch_dimension_count (`int`)**: Number of batch dimension variants to test during benchmarking.
- **min_4d_dimensions (`int`)**: Minimum number of 4D dimension variants to benchmark.
- **min_spatial_dimensions (`int`)**: Minimum number of spatial dimension variants to benchmark.

> **Note:** The remaining ops (`create_export_directory_op`, `extract_model_routines_op`, `extract_model_parameters_op`, `export_encoder_to_onnx_op`, `export_decoder_to_onnx_op`, `compute_onnx_embeddings_op`, `reconstruct_bscans_op`, `validate_reconstructed_bscans_op`) run with internally derived parameters from their inputs and resources.

______________________________________________________________________

### **resources**

Defines storage locations and job settings.

#### **emat_input_storage**

```yaml
emat_input_storage:
  config:
    experiment_id: LCU_Foster_Separator_801
    sensor_id: rofm-n01-0006
    subfolder: wf
```

- **sensor_id (`str`)**: Sensor identifier.
- **experiment_id (`str`)**: Experiment identifier.
- **subfolder (`str`)**: Subfolder within the input storage (e.g., `wf` for waveform data).

> **Note:** The `input_base_path` parameter defaults to the environment variable or a local path and can be omitted when using the default.

#### **set_configuration**

```yaml
set_configuration:
  config:
    save_as_sensor_config: false
```

- **save_as_sensor_config (`bool`)**: Whether to save the current job configuration as a sensor configuration for automated reruns.

> **Note:** The `export_storage` and `mlflow_resource` resources are also required by this job but use default configuration. Add explicit sections to the YAML if you need to override defaults (e.g., custom export base path or MLflow tracking URI).

______________________________________________________________________

## 3. Running the Job

1. **Ensure you have met the job dependencies** (see the "Job Dependencies" section above).

   - A fitted fingerprint model must be registered in MLflow.
   - A small sample of EMAT sensor data must be available for validation.

1. **Edit the YAML file** to match your model, sensor, and data locations. Ensure the `registered_model_name` and `version` point to the model you want to export.

1. **(Optional) Switch to Azure storage** by editing the relevant resource paths:

   ```yaml
   # emat_input_storage:
   #   config:
   #     input_base_path: az://iothub
   ```

1. **Start the job** using Dagster or your orchestration tool, referencing this YAML file as the configuration. For running this Dagster pipeline from PowerShell, use the command:

   ```powershell
   dagster job execute `
     -m flowanalyzer.definitions `
     -j 90_job_model_to_onnx_conversion `
     --config "./configs/jobs/export/90_job_model_to_onnx_conversion.yaml"
   ```

______________________________________________________________________

## 4. Tips

- **Environment Variables**: You can override storage paths using environment variables (see `resources.py` for details).
- **Decoder Export**: Set `skip_decoder_export: false` to include the decoder in the ONNX export. This requires the model's decoder to accept only the encoder embedding as input.
- **Validation Tolerance**: Adjust `absolute_tolerance` based on your precision requirements. Smaller values provide stricter validation but may fail for models with higher numerical variance.
- **Benchmarking**: The benchmark ops test multiple batch sizes and spatial dimensions to characterize performance across deployment scenarios.
- **MLflow Tracking**: The source model is loaded from MLflow. Use `poe mlflow-ui` to inspect available models and versions.
- **Export Output**: The ONNX files, normalization parameters, and configuration are saved to the export directory for deployment.
- **Debugging**: Use Dagster logs to monitor each stage. The 4-stage pipeline provides clear progress markers.

______________________________________________________________________

## 5. References

- [Dagster Documentation](https://docs.dagster.io/)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [ONNX Runtime Documentation](https://onnxruntime.ai/docs/)
- [Azure Blob Storage](https://learn.microsoft.com/en-us/azure/storage/blobs/storage-blobs-introduction)

______________________________________________________________________

**For further customization, refer to the Python source files in `flowanalyzer/export` and update the YAML as needed for your use case.**
