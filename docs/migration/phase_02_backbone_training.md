# Phase 2: Backbone Training Job

**Job**: `job_backbone_training` → `job_backbone_training_ops`\
**Sensor Triggered**: No\
**Complexity**: High (7 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/backbone/assets.py`:

1. `backbone_get_datasets_metadata` - Load dataset metadata
1. `backbone_val_files` - Get validation file list
1. `backbone_train_files` - Get training file list
1. `backbone_test_files` - Get test file list
1. `backbone_trained_model` - Train backbone model
1. `backbone_evaluated_model` - Evaluate on test set
1. `backbone_logged_model` - Log model to MLflow

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/backbone/ops/training.py`

**Jobs**: `flowanalyzer/backbone/jobs.py`

______________________________________________________________________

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

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/backbone/ops/training.py`
- [ ] Implement 7 ops
- [ ] Create `flowanalyzer/backbone/jobs.py`
- [ ] Define `job_backbone_training_ops` in jobs.py
- [ ] Create `BackboneTrainingOpConfig` in `backbone/configs.py`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/backbone/ops/test_training.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(backbone): migrate backbone training to op job`

______________________________________________________________________

## Notes

- MLflow logging must be stateless per run
- Model checkpointing logic should remain in training op
- Evaluation op can run in parallel with logging if needed
