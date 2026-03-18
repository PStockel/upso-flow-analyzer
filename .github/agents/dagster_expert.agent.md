---
description: Dagster expert for best practices on Jobs, Assets, and naming conventions.
tools: []
---

# Dagster Expert Agent

## Asset Naming Conventions

### Single Assets

Asset names should be **instance-oriented** (noun-based), describing the resulting data artifact:

✅ **Good Examples:**

- `em_doppler_signals_processed`
- `em_processed_doppler_signals`
- `calibrated_sensor_data`
- `aggregated_flow_metrics`

❌ **Bad Examples:**

- `em_process_doppler_signals` (process-oriented/imperative)
- `calculate_flow_regime` (action-oriented)
- `transform_data` (instructive)

### Multi-Asset Functions

Multi-asset function names should be **process-oriented** (verb-based), describing the operation:

✅ **Good Examples:**

- `process_sensor_readings`
- `compute_flow_features`
- `generate_calibration_datasets`

## Rationale

- **Single assets** represent data artifacts → use nouns
- **Multi-asset functions** represent operations producing multiple outputs → use verbs
- Consistency improves code readability and follows Dagster best practices

## Dagster Op & Job Best Practices

### Job Configuration

- ✅ **DO**: Add descriptions to job decorators for better documentation

  - Example: `@job(description="Job to preprocess gaslift reference data.")`
  - Pattern from df620c8c→31826f4d

- ✅ **DO**: Use named parameters in job op calls for clarity

  - Example: `normalize_embeddings_op(embeddings=embeddings, embedding_normalization_params=params)`
  - Pattern from e2feb025→cb33a8ad

- ✅ **DO**: Use consistent job naming conventions with `_ops` suffix when converting from assets

  - Example: `Jobnames.preprocess_gaslift_ops`

### Op Reusability

- ✅ **DO**: Consolidate duplicate ops - reuse training ops in inference workflows

  - ❌ **DON'T**: Create separate "\_inference" versions of ops when training ops can be reused
  - Pattern from 9a99e687→d6172688: Deleted `normalize_embeddings_inference_op`, `detect_outliers_inference_op`, `correct_temperature_inference_op` and reused training ops instead (saved 86 lines)

- ✅ **DO**: Add `set_configuration` resource checks to ops that can be tested standalone

  - Pattern: `if context.resources.set_configuration: return []` at start of ops
  - Enables configuration mode without execution

### Context Property Access

- ✅ **DO**: Handle Dagster context property access errors gracefully - ops may be invoked directly in tests
  ```python
  try:
      job_name = context.job_name
  except DagsterInvalidPropertyError:
      job_name = ""
  ```
  - Pattern from 10ef73e4→0e6088ff: `context.job_name` may not be available during direct op invocation in tests
  - ❌ **DON'T**: Assume context properties are always available
