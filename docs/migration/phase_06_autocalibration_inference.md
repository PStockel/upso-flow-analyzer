# Phase 6: Autocalibration Inference Job

**Job**: `job_autocalibration_inference` → `job_autocalibration_inference_ops`\
**Sensor Triggered**: **YES** ⚠️\
**Complexity**: High (9 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/autocalibration/assets_inference.py`:

1. `sensor_configuration` - Load sensor config
1. `ac_embedding_files` - Collect embedding files
1. `ac_embeddings_loaded` - Load embeddings
1. `ac_load_model` - Load all fitted models/params
1. `ac_embeddings_normalized` - Normalize embeddings
1. `ac_embedding_outliers` - Detect outliers
1. `ac_embeddings_preprocessed` - Apply preprocessing
1. `ac_embeddings_temperature_corrected` - Apply temperature correction
1. `ac_flow_estimations` - Estimate flows and save

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/autocalibration/ops/inference.py` (SHARED with Phase 7)

**Jobs**: `flowanalyzer/autocalibration/jobs.py` (extend from Phase 5)

### Shared Ops (from Phase 4)

Import from `flowanalyzer/automation/ops/sensor_ops.py`:

```python
from flowanalyzer.automation.ops.sensor_ops import load_sensor_configuration_op
```

______________________________________________________________________

## Op Definitions

### `load_sensor_configuration_op`

- **IMPORT** from `flowanalyzer.automation.ops.sensor_ops` (created in Phase 4)

### `collect_embedding_files_op`

- **Input**: Config with time range
- **Output**: `list[Path]` to embedding files
- **Resources**: `output_storage`

### `load_embeddings_op`

- **Input**: Embedding file paths
- **Output**: Loaded embeddings array
- **Logic**: Reuse `autocalibration/ops/loading.py`

### `load_autocalibration_models_op`

- **Input**: Config with model paths/versions
- **Output**: Dict of all models (normalization, preprocessing, temperature, outlier, regression)
- **Resources**: `output_storage`

### `normalize_embeddings_op`

- Apply normalization parameters

### `detect_outliers_op`

- Apply outlier detection model

### `preprocess_embeddings_op`

- Apply PCA/whitening

### `correct_temperature_op`

- Apply temperature correction

### `estimate_flows_op`

- **Input**: Preprocessed embeddings, model
- **Output**: Flow estimations
- **Side Effect**: Save to storage
- **Resources**: `output_storage`

______________________________________________________________________

## Sensor Update

**File**: `flowanalyzer/automation/sensors.py`

Update `autocalibration_inference_sensor`:

```python
@sensor(
    name="autocalibration_inference_sensor",
    job_name=Jobnames.autocalibration_inference_ops,  # Changed
    ...
)
```

**File**: `flowanalyzer/automation/autocalibration.py`

Update `autocalibration_job_sensor()` for op job config structure.

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/autocalibration/ops/inference.py` (SHARED with Phase 7)
- [ ] Import `load_sensor_configuration_op` from `flowanalyzer.automation.ops.sensor_ops`
- [ ] Implement 8 inference ops (will be reused in Phase 7)
- [ ] Add `job_autocalibration_inference_ops` to `autocalibration/jobs.py`
- [ ] Create `AutocalibrationInferenceOpConfig`
- [ ] Add `Jobnames.autocalibration_inference_ops` to `utils/filenames.py`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Update sensor to use new job
- [ ] Write unit tests in `tests/unit/autocalibration/ops/test_inference.py`
- [ ] **Write concurrency test** (2+ configs simultaneously)
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test sensor triggering in Dagster UI
- [ ] Commit: `feat(autocalibration): migrate autocalibration inference to op job and update sensor`

______________________________________________________________________

## Notes

- **Critical**: Test concurrent execution
- Model loading must be stateless
- Depends on Phase 5 for trained models
- Verify embedding file discovery logic works in concurrent scenarios
- **IMPORTANT**: Creates `flowanalyzer/autocalibration/ops/inference.py`
- These inference ops will be reused in Phase 7 (test job)
- **Dependencies**: Requires Phase 4 completion (uses shared `load_sensor_configuration_op`)
