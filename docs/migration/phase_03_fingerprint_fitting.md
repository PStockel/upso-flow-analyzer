# Phase 3: Fingerprint Fitting Job

**Job**: `job_fingerprint_fitting` → `job_fingerprint_fitting_ops`\
**Sensor Triggered**: No\
**Complexity**: Medium (5 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/fingerprint/`:

1. `get_sensor_files` - Collect sensor files (from `data/assets.py`)
1. `fp_save_fitting_configs` - Save preprocessing configs
1. `fp_normalization_parameters` - Fit normalization parameters
1. `fp_model` - Train fingerprint model
1. `fp_model_logged` - Log model to MLflow

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/fingerprint/ops/fitting.py`

**Jobs**: `flowanalyzer/fingerprint/jobs.py`

### Shared Ops (from Phase 1)

Import from `flowanalyzer/data/ops/common_ops.py`:

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
```

______________________________________________________________________

## Op Definitions

### `collect_sensor_files_op`

- **IMPORT** from `flowanalyzer.data.ops.common_ops` (created in Phase 1)
- Do NOT recreate this op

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

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/fingerprint/ops/fitting.py`
- [ ] Import `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- [ ] Implement 4 ops (save, fit, train, log)
- [ ] Create `flowanalyzer/fingerprint/jobs.py`
- [ ] Define `job_fingerprint_fitting_ops` in jobs.py
- [ ] Create `FingerprintFittingOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/fingerprint/ops/test_fitting.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(fingerprint): migrate fingerprint fitting to op job`

______________________________________________________________________

## Notes

- Model training includes autoencoder training
- Config saving is important for reproducibility
- **Dependencies**: Requires Phase 1 completion (uses shared `collect_sensor_files_op`)
