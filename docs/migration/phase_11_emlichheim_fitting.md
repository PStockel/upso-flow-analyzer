# Phase 11: Emlichheim Fitting Job

**Job**: `job_emlichheim_fitting` → `job_emlichheim_fitting_ops`\
**Sensor Triggered**: No\
**Complexity**: Low (2 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/emlichheim/assets.py`:

1. `get_sensor_files` - Collect sensor files
1. `em_logged_noise_cleaning_model` - Fit and log noise cleaning transfer function

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/emlichheim/ops/fitting.py`

**Jobs**: `flowanalyzer/emlichheim/jobs.py`

### Shared Ops (from Phase 1)

Import from `flowanalyzer/data/ops/common_ops.py`:

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
```

______________________________________________________________________

## Op Definitions

### `collect_sensor_files_op`

- **IMPORT** from `flowanalyzer.data.ops.common_ops` (created in Phase 1)

### `fit_noise_cleaning_model_op`

- **Input**: Sensor files, config
- **Output**: Fitted transfer function parameters
- **Logic**: Reuse `emlichheim/ops/transfer_function.py`
- **Resources**: `output_storage`

### `log_noise_cleaning_model_op`

- **Input**: Transfer function params
- **Output**: Saved model path
- **Resources**: `output_storage`, `mlflow_resource`

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/emlichheim/ops/fitting.py`
- [ ] Import `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- [ ] Implement 2 ops (fit and log)
- [ ] Create `flowanalyzer/emlichheim/jobs.py`
- [ ] Define `job_emlichheim_fitting_ops` in jobs.py
- [ ] Create `EmlichheimFittingOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/emlichheim/ops/test_fitting.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(emlichheim): migrate emlichheim fitting to op job`

______________________________________________________________________

## Notes

- Experimental feature for Emlichheim site
- Transfer function for noise cleaning in Doppler signals
- Simple two-step pipeline
- **Dependencies**: Requires Phase 1 completion (uses shared `collect_sensor_files_op`)
