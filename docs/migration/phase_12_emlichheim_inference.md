# Phase 12: Emlichheim Inference Job

**Job**: `job_emlichheim_inference` → `job_emlichheim_inference_ops`\
**Sensor Triggered**: **YES** ⚠️\
**Complexity**: Medium (4 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/emlichheim/assets.py`:

1. `sensor_configuration` - Load sensor config
1. `get_sensor_files` - Collect sensor files
1. `em_doppler_signals_processed` - Process Doppler signals
1. `em_noise_cleaning_model` - Load noise cleaning model

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/emlichheim/ops/inference.py`

**Jobs**: `flowanalyzer/emlichheim/jobs.py` (extend from Phase 11)

### Shared Ops (from Phase 1 and 4)

Import from `flowanalyzer/data/ops/common_ops.py`:

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
```

Import from `flowanalyzer/automation/ops/sensor_ops.py`:

```python
from flowanalyzer.automation.ops.sensor_ops import load_sensor_configuration_op
```

______________________________________________________________________

## Op Definitions

### `load_sensor_configuration_op`

- **IMPORT** from `flowanalyzer.automation.ops.sensor_ops` (created in Phase 4)

### `collect_sensor_files_op`

- **IMPORT** from `flowanalyzer.data.ops.common_ops` (created in Phase 1)

### `load_noise_cleaning_model_op`

- **Input**: Config with model path
- **Output**: Loaded transfer function model
- **Resources**: `output_storage`

### `process_doppler_signals_op`

- **Input**: Sensor files, noise cleaning model
- **Output**: Processed Doppler signals
- **Logic**: Reuse `emlichheim/ops/doppler_evaluation.py`
- **Resources**: `output_storage`

______________________________________________________________________

## Sensor Update

**File**: `flowanalyzer/automation/sensors.py`

Update `emlichheim_inference_sensor`:

```python
@sensor(
    name="emlichheim_inference_sensor",
    job_name=Jobnames.emlichheim_inference_ops,  # Changed
    ...
)
```

**File**: `flowanalyzer/automation/emlichheim.py`

Update `emlichheim_job_sensor()` for op job config.

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/emlichheim/ops/inference.py`
- [ ] Import `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- [ ] Import `load_sensor_configuration_op` from `flowanalyzer.automation.ops.sensor_ops`
- [ ] Implement 2 ops (load model, process signals)
- [ ] Add `job_emlichheim_inference_ops` to `emlichheim/jobs.py`
- [ ] Create `EmlichheimInferenceOpConfig`
- [ ] Add `Jobnames.emlichheim_inference_ops` to `utils/filenames.py`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Update sensor to use new job
- [ ] Write unit tests in `tests/unit/emlichheim/ops/test_inference.py`
- [ ] **Write concurrency test** (2+ configs simultaneously)
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test sensor triggering in Dagster UI
- [ ] Commit: `feat(emlichheim): migrate emlichheim inference to op job and update sensor`

______________________________________________________________________

## Notes

- **Last sensor-triggered job** to migrate
- Test concurrent execution
- Verify Doppler signal processing works correctly
- Default status is STOPPED - verify this is preserved
- **Dependencies**: Requires Phase 1 and 4 completion (uses shared ops)
