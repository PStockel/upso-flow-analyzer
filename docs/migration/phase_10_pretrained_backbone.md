# Phase 10: Pretrained Backbone Registration Job

**Job**: `job_pretrained_backbone` → `job_pretrained_backbone_ops`  
**Sensor Triggered**: No  
**Complexity**: Very Low (1 asset)

---

## Current Assets

Located in `flowanalyzer/model/assets_pretrained.py`:

1. `pretrained_backbone` - Register pretrained model to MLflow

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/model/ops/job_ops.py`

---

## Op Definitions

### `register_pretrained_backbone_op`
- **Input**: Config with model path, name, version
- **Output**: MLflow run_id
- **Logic**: Load PyTorch model and register to MLflow
- **Resources**: `mlflow_resource`

---

## Implementation Checklist

- [ ] Create `flowanalyzer/model/ops/job_ops.py`
- [ ] Implement `register_pretrained_backbone_op`
- [ ] Define `job_pretrained_backbone_ops`
- [ ] Create `PretrainedBackboneOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write test
- [ ] Run pre-commit
- [ ] Commit: `feat(model): migrate pretrained backbone registration to op job`

---

## Notes

- Simplest migration (single op)
- Used to register externally trained models
- Good for testing op pattern on simple case
