# Phase 3: Fingerprint Fitting Job

**Job**: `job_fingerprint_fitting` → `job_fingerprint_fitting_ops`  
**Sensor Triggered**: No  
**Complexity**: Medium (5 assets)

---

## Current Assets

Located in `flowanalyzer/fingerprint/`:

1. `get_sensor_files` - Collect sensor files (from `data/assets.py`)
2. `fp_save_fitting_configs` - Save preprocessing configs
3. `fp_normalization_parameters` - Fit normalization parameters
4. `fp_model` - Train fingerprint model
5. `fp_model_logged` - Log model to MLflow

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/fingerprint/ops/job_ops.py`

---

## Op Definitions

### `collect_sensor_files_op`
- Reuse from Phase 1 or duplicate in fingerprint/ops/

### `save_fitting_configs_op`
- **Input**: Config objects
- **Output**: Saved config paths
- **Resources**: `output_storage`

### `fit_normalization_parameters_op`
- **Input**: Sensor files, configs
- **Output**: `BscanNormalizationParams`
- **Logic**: Reuse `flowanalyzer/fingerprint/ops/normalizationbatched.py`
- **Resources**: `fp_preprocessing_config`

### `train_fingerprint_model_op`
- **Input**: Sensor files, normalization params
- **Output**: Trained fingerprint model
- **Resources**: `mlflow_resource`

### `log_fingerprint_model_op`
- **Input**: Trained model, configs
- **Output**: MLflow run_id/version
- **Resources**: `mlflow_resource`

---

## Implementation Checklist

- [ ] Create `flowanalyzer/fingerprint/ops/job_ops.py`
- [ ] Implement 5 ops
- [ ] Define `job_fingerprint_fitting_ops`
- [ ] Create `FingerprintFittingOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(fingerprint): migrate fingerprint fitting to op job`

---

## Notes

- Model training includes autoencoder training
- Config saving is important for reproducibility
- Consider shared sensor file collection op across phases
