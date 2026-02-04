# Phase 11: Emlichheim Fitting Job

**Job**: `job_emlichheim_fitting` → `job_emlichheim_fitting_ops`  
**Sensor Triggered**: No  
**Complexity**: Low (2 assets)

---

## Current Assets

Located in `flowanalyzer/emlichheim/assets.py`:

1. `get_sensor_files` - Collect sensor files
2. `em_logged_noise_cleaning_model` - Fit and log noise cleaning transfer function

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/emlichheim/ops/job_ops.py`

---

## Op Definitions

### `collect_sensor_files_op`
- Reuse from previous phases

### `fit_noise_cleaning_model_op`
- **Input**: Sensor files, config
- **Output**: Fitted transfer function parameters
- **Logic**: Reuse `emlichheim/ops/transfer_function.py`
- **Resources**: `output_storage`

### `log_noise_cleaning_model_op`
- **Input**: Transfer function params
- **Output**: Saved model path
- **Resources**: `output_storage`, `mlflow_resource`

---

## Implementation Checklist

- [ ] Create `emlichheim/ops/job_ops.py`
- [ ] Implement 3 ops (reuse sensor files op)
- [ ] Define `job_emlichheim_fitting_ops`
- [ ] Create `EmlichheimFittingOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(emlichheim): migrate emlichheim fitting to op job`

---

## Notes

- Experimental feature for Emlichheim site
- Transfer function for noise cleaning in Doppler signals
- Simple two-step pipeline
