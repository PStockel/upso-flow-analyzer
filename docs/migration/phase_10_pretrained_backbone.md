# Phase 10: Pretrained Backbone Registration Job

**Job**: `job_pretrained_backbone` → `job_pretrained_backbone_ops`\
**Sensor Triggered**: No\
**Complexity**: Very Low (1 asset)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/model/assets_pretrained.py`:

1. `pretrained_backbone` - Register pretrained model to MLflow

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/model/ops/registration.py`

**Jobs**: `flowanalyzer/model/jobs.py`

______________________________________________________________________

## Op Definitions

### `register_pretrained_backbone_op`

- **Input**: Config with model path, name, version
- **Output**: MLflow run_id
- **Logic**: Load PyTorch model and register to MLflow
- **Resources**: `mlflow_resource`

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/model/ops/registration.py`
- [ ] Implement `register_pretrained_backbone_op`
- [ ] Create `flowanalyzer/model/jobs.py`
- [ ] Define `job_pretrained_backbone_ops` in jobs.py
- [ ] Create `PretrainedBackboneOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/model/ops/test_registration.py`
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(model): migrate pretrained backbone registration to op job`

______________________________________________________________________

## Notes

- Simplest migration (single op)
- Used to register externally trained models
- Good for testing op pattern on simple case
