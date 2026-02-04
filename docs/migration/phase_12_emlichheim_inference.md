# Phase 12: Emlichheim Inference Job

**Job**: `job_emlichheim_inference` → `job_emlichheim_inference_ops`  
**Sensor Triggered**: **YES** ⚠️  
**Complexity**: Medium (4 assets)

---

## Current Assets

Located in `flowanalyzer/emlichheim/assets.py`:

1. `sensor_configuration` - Load sensor config
2. `get_sensor_files` - Collect sensor files
3. `em_doppler_signals_processed` - Process Doppler signals
4. `em_noise_cleaning_model` - Load noise cleaning model

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/emlichheim/ops/job_ops.py` (extend from Phase 11)

---

## Op Definitions

### `load_sensor_configuration_op`
- Reuse from Phase 4

### `collect_sensor_files_op`
- Reuse from previous phases

### `load_noise_cleaning_model_op`
- **Input**: Config with model path
- **Output**: Loaded transfer function model
- **Resources**: `output_storage`

### `process_doppler_signals_op`
- **Input**: Sensor files, noise cleaning model
- **Output**: Processed Doppler signals
- **Logic**: Reuse `emlichheim/ops/doppler_evaluation.py`
- **Resources**: `output_storage`

---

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

---

## Implementation Checklist

- [ ] Implement 4 ops in `emlichheim/ops/job_ops.py`
- [ ] Define `job_emlichheim_inference_ops`
- [ ] Create `EmlichheimInferenceOpConfig`
- [ ] Add `Jobnames.emlichheim_inference_ops`
- [ ] Add job to `get_job_list()`
- [ ] Update sensor to use new job
- [ ] Write unit tests
- [ ] **Write concurrency test**
- [ ] Run pre-commit
- [ ] Test sensor triggering
- [ ] Commit: `feat(emlichheim): migrate emlichheim inference to op job and update sensor`

---

## Notes

- **Last sensor-triggered job** to migrate
- Test concurrent execution
- Verify Doppler signal processing works correctly
- Default status is STOPPED - verify this is preserved
