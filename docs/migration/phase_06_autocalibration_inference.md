# Phase 6: Autocalibration Inference Job

**Job**: `job_autocalibration_inference` → `job_autocalibration_inference_ops`  
**Sensor Triggered**: **YES** ⚠️  
**Complexity**: High (9 assets)

---

## Current Assets

Located in `flowanalyzer/autocalibration/assets_inference.py`:

1. `sensor_configuration` - Load sensor config
2. `ac_embedding_files` - Collect embedding files
3. `ac_embeddings_loaded` - Load embeddings
4. `ac_load_model` - Load all fitted models/params
5. `ac_embeddings_normalized` - Normalize embeddings
6. `ac_embedding_outliers` - Detect outliers
7. `ac_embeddings_preprocessed` - Apply preprocessing
8. `ac_embeddings_temperature_corrected` - Apply temperature correction
9. `ac_flow_estimations` - Estimate flows and save

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/autocalibration/ops/job_ops_inference.py`

---

## Op Definitions

### `load_sensor_configuration_op`
- Reuse from Phase 4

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

---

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

---

## Implementation Checklist

- [ ] Create `autocalibration/ops/job_ops_inference.py`
- [ ] Implement 9 ops
- [ ] Define `job_autocalibration_inference_ops`
- [ ] Create `AutocalibrationInferenceOpConfig`
- [ ] Add `Jobnames.autocalibration_inference_ops`
- [ ] Add job to `get_job_list()`
- [ ] Update sensor to use new job
- [ ] Write unit tests
- [ ] **Write concurrency test**
- [ ] Run pre-commit
- [ ] Test sensor triggering
- [ ] Commit: `feat(autocalibration): migrate autocalibration inference to op job and update sensor`

---

## Notes

- **Critical**: Test concurrent execution
- Model loading must be stateless
- Depends on Phase 5 for trained models
- Verify embedding file discovery logic works in concurrent scenarios
