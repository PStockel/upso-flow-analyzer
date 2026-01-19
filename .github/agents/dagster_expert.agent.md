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
