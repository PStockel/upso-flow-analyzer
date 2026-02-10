# Phase 4: Fingerprint Inference Job

**Job**: `job_fingerprint_inference` → `job_fingerprint_inference_ops`\
**Sensor Triggered**: **YES** ⚠️\
**Complexity**: Medium (4 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/fingerprint/`:

1. `sensor_configuration` - Load sensor config (from `automation/assets.py`)
1. `get_sensor_files` - Collect sensor files
1. `fp_model` - Load fingerprint model from MLflow
1. `fp_fingerprints` - Compute and save fingerprints

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/fingerprint/ops/inference.py`

**Shared Ops**: `flowanalyzer/automation/ops/sensor_ops.py` (CREATED IN THIS PHASE)

```python
@op
def load_sensor_configuration_op(...)
    # Will be reused in Phases 6 and 12
```

**Jobs**: `flowanalyzer/fingerprint/jobs.py` (extend from Phase 3)

### Shared Ops (from Phase 1)

Import from `flowanalyzer/data/ops/common_ops.py`:

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
```

______________________________________________________________________

## Op Definitions

### `load_sensor_configuration_op`

- **CREATE** in `flowanalyzer/automation/ops/sensor_ops.py` (SHARED)
- Will be reused in Phases 6 and 12
- **Input**: Config (may be empty if `set_configuration=True`)
- **Output**: Sensor config dict or empty
- **Resources**: `set_configuration`, `configuration_storage`

### `collect_sensor_files_op`

- **IMPORT** from `flowanalyzer.data.ops.common_ops` (created in Phase 1)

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

______________________________________________________________________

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

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/automation/ops/sensor_ops.py` (SHARED)
- [ ] Implement `load_sensor_configuration_op` (reused in Phases 6, 12)
- [ ] Create `flowanalyzer/fingerprint/ops/inference.py`
- [ ] Import `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- [ ] Import `load_sensor_configuration_op` from `flowanalyzer.automation.ops.sensor_ops`
- [ ] Implement `load_fingerprint_model_op` and `compute_fingerprints_op`
- [ ] Add `job_fingerprint_inference_ops` to `fingerprint/jobs.py`
- [ ] Create `FingerprintInferenceOpConfig`
- [ ] Add `Jobnames.fingerprint_inference_ops` to `utils/filenames.py`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Update sensor to use `fingerprint_inference_ops`
- [ ] Write unit tests in `tests/unit/fingerprint/ops/test_inference.py`
- [ ] Write unit tests in `tests/unit/automation/ops/test_sensor_ops.py`
- [ ] **Write concurrency test** (2+ configs simultaneously)
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test sensor triggering in Dagster UI
- [ ] Commit: `feat(fingerprint): migrate fingerprint inference to op job and update sensor`

______________________________________________________________________

## Notes

- **Critical**: Test concurrent execution with different sensor_ids
- Verify no race conditions in file writing
- Sensor config format may need adjustment for op jobs
- Model loading must be per-run (no shared state)
- **IMPORTANT**: Creates `flowanalyzer/automation/ops/sensor_ops.py`
- `load_sensor_configuration_op` will be reused in Phases 6 and 12
- **Dependencies**: Requires Phase 1 completion (uses shared `collect_sensor_files_op`)
