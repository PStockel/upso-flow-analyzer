# Phase 2: Backbone Training Job

**Job**: `job_backbone_training` → `job_backbone_training_ops`  
**Sensor Triggered**: No  
**Complexity**: High (7 assets)

---

## Current Assets

Located in `flowanalyzer/backbone/assets.py`:

1. `backbone_get_datasets_metadata` - Load dataset metadata
2. `backbone_val_files` - Get validation file list
3. `backbone_train_files` - Get training file list
4. `backbone_test_files` - Get test file list
5. `backbone_trained_model` - Train backbone model
6. `backbone_evaluated_model` - Evaluate on test set
7. `backbone_logged_model` - Log model to MLflow

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/backbone/ops/job_ops.py`

---

## Op Definitions

### `load_datasets_metadata_op`
- **Input**: Config with dataset name/version
- **Output**: Dataset metadata for train/val/test
- **Resources**: `dataset_storage`

### `get_validation_files_op`
- **Input**: Dataset metadata
- **Output**: `list[Path]` to validation HDF5 files
- **Resources**: `dataset_storage`

### `get_train_files_op`
- **Input**: Dataset metadata
- **Output**: `list[Path]` to training HDF5 files
- **Resources**: `dataset_storage`

### `get_test_files_op`
- **Input**: Dataset metadata
- **Output**: `list[Path]` to test HDF5 files
- **Resources**: `dataset_storage`

### `train_backbone_model_op`
- **Input**: Train files, val files, config
- **Output**: Trained PyTorch model
- **Logic**: Reuse training logic from existing ops
- **Resources**: MLflow tracking

### `evaluate_backbone_model_op`
- **Input**: Trained model, test files
- **Output**: Evaluation metrics dict
- **Logic**: Reuse `flowanalyzer/backbone/ops/evaluation.py`
- **Resources**: None

### `log_backbone_model_op`
- **Input**: Trained model, evaluation metrics
- **Output**: MLflow run_id
- **Logic**: Log to MLflow registry
- **Resources**: `mlflow_resource`

---

## Implementation Checklist

- [ ] Create `flowanalyzer/backbone/ops/job_ops.py`
- [ ] Implement 7 ops
- [ ] Define `job_backbone_training_ops`
- [ ] Create `BackboneTrainingOpConfig` in `backbone/configs.py`
- [ ] Add job to `get_job_list()`
- [ ] Write unit tests
- [ ] Write integration test
- [ ] Run pre-commit
- [ ] Test in Dagster UI
- [ ] Commit: `feat(backbone): migrate backbone training to op job`

---

## Notes

- MLflow logging must be stateless per run
- Model checkpointing logic should remain in training op
- Evaluation op can run in parallel with logging if needed
