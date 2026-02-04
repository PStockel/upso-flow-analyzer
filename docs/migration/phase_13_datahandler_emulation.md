# Phase 13: Datahandler Emulation Job

**Job**: `job_datahandler_emulation` → `job_datahandler_emulation_ops`  
**Sensor Triggered**: No  
**Complexity**: Low (2 assets)

---

## Current Assets

Located in `flowanalyzer/features/assets.py`:

1. `get_sensor_files` - Collect sensor files
2. `datahandler_features` - Extract features using datahandler emulation

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/features/ops/job_ops.py`

---

## Op Definitions

### `collect_sensor_files_op`
- Reuse from previous phases

### `extract_datahandler_features_op`
- **Input**: Sensor files, config
- **Output**: Extracted features
- **Logic**: Reuse `features/ops/feature.py`
- **Resources**: `output_storage`

---

## Implementation Checklist

- [ ] Create `features/ops/job_ops.py`
- [ ] Implement 2 ops
- [ ] Define `job_datahandler_emulation_ops`
- [ ] Create `DatahandlerEmulationOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(features): migrate datahandler emulation to op job`

---

## Notes

- Emulates hu-apps datahandler feature extraction
- Used for compatibility with legacy systems
- Simple two-step pipeline
