# Phase 13: Datahandler Emulation Job

**Job**: `job_datahandler_emulation` → `job_datahandler_emulation_ops`\
**Sensor Triggered**: No\
**Complexity**: Low (2 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/features/assets.py`:

1. `get_sensor_files` - Collect sensor files
1. `datahandler_features` - Extract features using datahandler emulation

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/features/ops/extraction.py`

**Jobs**: `flowanalyzer/features/jobs.py`

### Shared Ops (from Phase 1)

Import from `flowanalyzer/data/ops/common_ops.py`:

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
```

______________________________________________________________________

## Op Definitions

### `collect_sensor_files_op`

- **IMPORT** from `flowanalyzer.data.ops.common_ops` (created in Phase 1)

### `extract_datahandler_features_op`

- **Input**: Sensor files, config
- **Output**: Extracted features
- **Logic**: Reuse `features/ops/feature.py`
- **Resources**: `output_storage`

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/features/ops/extraction.py`
- [ ] Import `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- [ ] Implement `extract_datahandler_features_op`
- [ ] Create `flowanalyzer/features/jobs.py`
- [ ] Define `job_datahandler_emulation_ops` in jobs.py
- [ ] Create `DatahandlerEmulationOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/features/ops/test_extraction.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(features): migrate datahandler emulation to op job`

______________________________________________________________________

## Notes

- Emulates hu-apps datahandler feature extraction
- Used for compatibility with legacy systems
- Simple two-step pipeline
- **Dependencies**: Requires Phase 1 completion (uses shared `collect_sensor_files_op`)
