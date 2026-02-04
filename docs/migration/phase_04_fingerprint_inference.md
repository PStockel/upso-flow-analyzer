# Phase 4: Fingerprint Inference Job

**Job**: `job_fingerprint_inference` → `job_fingerprint_inference_ops`  
**Sensor Triggered**: **YES** ⚠️  
**Complexity**: Medium (4 assets)

---

## Current Assets

Located in `flowanalyzer/fingerprint/`:

1. `sensor_configuration` - Load sensor config (from `automation/assets.py`)
2. `get_sensor_files` - Collect sensor files
3. `fp_model` - Load fingerprint model from MLflow
4. `fp_fingerprints` - Compute and save fingerprints

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/fingerprint/ops/job_ops.py` (extend from Phase 3)

---

## Op Definitions

### `load_sensor_configuration_op`
- **Input**: Config (may be empty if `set_configuration=True`)
- **Output**: Sensor config dict or empty
- **Resources**: `set_configuration`, `configuration_storage`

### `collect_sensor_files_op`
- Reuse from previous phases

### `load_fingerprint_model_op`
- **Input**: Config with MLflow model reference (run_id/version)
- **Output**: Loaded PyTorch model
- **Logic**: Load from MLflow registry
- **Resources**: `mlflow_resource`, `output_storage`

### `compute_fingerprints_op`
- **Input**: Sensor files, model, configs
- **Output**: Computed embeddings/fingerprints
- **Logic**: Reuse inference logic from `assets_inference.py`
- **Resources**: `output_storage`, `fp_preprocessing_config`

---

## Sensor Update

**File**: `flowanalyzer/automation/sensors.py`

Update `fingerprint_inference_sensor`:
```python
@sensor(
    name="fingerprint_inference_sensor",
    job_name=Jobnames.fingerprint_inference_ops,  # Changed
    ...
)
```

**File**: `flowanalyzer/automation/fingerprint.py`

Update `fingerprint_job_sensor()`:
- Adjust config structure for ops (may need `run_config` format change)
- Ensure proper handling of different sensor/experiment configs

---

## Implementation Checklist

- [ ] Implement 4 ops in `fingerprint/ops/job_ops.py`
- [ ] Define `job_fingerprint_inference_ops`
- [ ] Create `FingerprintInferenceOpConfig`
- [ ] Add `Jobnames.fingerprint_inference_ops` to `utils/filenames.py`
- [ ] Add job to `get_job_list()`
- [ ] Update sensor to use `fingerprint_inference_ops`
- [ ] Write unit tests
- [ ] **Write concurrency test** (2+ configs simultaneously)
- [ ] Run pre-commit
- [ ] Test sensor triggering in Dagster UI
- [ ] Commit: `feat(fingerprint): migrate fingerprint inference to op job and update sensor`

---

## Notes

- **Critical**: Test concurrent execution with different sensor_ids
- Verify no race conditions in file writing
- Sensor config format may need adjustment for op jobs
- Model loading must be per-run (no shared state)
