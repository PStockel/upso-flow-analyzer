# Phase 5: Autocalibration Training Job

**Job**: `job_autocalibration_train` → `job_autocalibration_train_ops`\
**Sensor Triggered**: No\
**Complexity**: Very High (15 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/autocalibration/assets.py` and `assets_train.py`:

1. `ac_embedding_files` - Collect embedding files
1. `ac_load_embeddings_train` - Load embeddings from HDF5
1. `ac_embedding_references` - Load reference flow data
1. `ac_embedding_references_filtered` - Filter reference data
1. `ac_embedding_normalization_parameters` - Fit embedding normalization
1. `ac_flow_normalization_parameters` - Fit flow normalization
1. `ac_references_normalized_train` - Normalize reference flows
1. `ac_embeddings_normalized_train` - Normalize embeddings
1. `ac_aggregate_embeddings_with_reference` - Aggregate embeddings + references
1. `ac_preprocessing` - Fit preprocessing (PCA/whitening)
1. `ac_embeddings_preprocessed_train` - Apply preprocessing
1. `ac_temperature_correction_model` - Fit temperature correction
1. `ac_embeddings_temperature_corrected_train` - Apply temperature correction
1. `ac_outlier_detection_model` - Fit outlier detection
1. `ac_model` - Train autocalibration regression model

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/autocalibration/ops/training.py`

**Jobs**: `flowanalyzer/autocalibration/jobs.py`

______________________________________________________________________

## Op Definitions

Group into logical pipeline stages:

### Stage 1: Data Loading

- `collect_embedding_files_op`
- `load_embeddings_op`
- `load_embedding_references_op`

### Stage 2: Data Filtering & Normalization

- `filter_embedding_references_op`
- `fit_embedding_normalization_op`
- `fit_flow_normalization_op`
- `normalize_references_op`
- `normalize_embeddings_op`
- `aggregate_embeddings_with_references_op`

### Stage 3: Preprocessing

- `fit_preprocessing_op` (PCA/whitening)
- `apply_preprocessing_op`

### Stage 4: Correction Models

- `fit_temperature_correction_op`
- `apply_temperature_correction_op`
- `fit_outlier_detection_op`

### Stage 5: Final Model

- `train_autocalibration_model_op`

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/autocalibration/ops/training.py`
- [ ] Implement 15 ops (reuse from `autocalibration/ops/`)
- [ ] Create `flowanalyzer/autocalibration/jobs.py`
- [ ] Define `job_autocalibration_train_ops` in jobs.py
- [ ] Create `AutocalibrationTrainOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/autocalibration/ops/test_training.py`
- [ ] Write integration test (focus on full pipeline)
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(autocalibration): migrate autocalibration training to op job`

______________________________________________________________________

## Notes

- Most complex migration (15 assets)
- Heavy reuse of existing ops in `autocalibration/ops/`
- Consider breaking into sub-graphs if too complex
- All fitted models/params must be saved to storage
