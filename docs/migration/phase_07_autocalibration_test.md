# Phase 7: Autocalibration Test Job

**Job**: `job_autocalibration_test` → `job_autocalibration_test_ops`\
**Sensor Triggered**: No\
**Complexity**: High (9 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/autocalibration/`:

1. `ac_embedding_files` - Collect embedding files
1. `ac_embeddings_loaded` - Load embeddings
1. `ac_embedding_references` - Load reference data
1. `ac_load_model` - Load all models
1. `ac_embeddings_normalized` - Normalize embeddings
1. `ac_embedding_outliers` - Detect outliers
1. `ac_embeddings_preprocessed` - Preprocess embeddings
1. `ac_embeddings_temperature_corrected` - Temperature correction
1. `ac_flow_estimations` - Estimate flows
1. `ac_evaluation_results` - Evaluate against references (from `assets_eval.py`)
1. `ac_aggegate_flowdata_with_reference` - Aggregate for analysis

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/autocalibration/ops/testing.py`

**Jobs**: `flowanalyzer/autocalibration/jobs.py` (extend from Phases 5 & 6)

### Shared Ops (from Phase 6)

Import most ops from `flowanalyzer/autocalibration/ops/inference.py`:

```python
from flowanalyzer.autocalibration.ops.inference import (
    collect_embedding_files_op,
    load_embeddings_op,
    load_autocalibration_models_op,
    normalize_embeddings_op,
    detect_outliers_op,
    preprocess_embeddings_op,
    correct_temperature_op,
    estimate_flows_op,
)
```

______________________________________________________________________

## Op Definitions

**Reuse** most ops from Phase 6 (`autocalibration/ops/inference.py`), add:

### `load_embedding_references_op`

- **Input**: Config
- **Output**: Reference flow data
- **Resources**: `reference_storage`

### `evaluate_autocalibration_op`

- **Input**: Flow estimations, reference data
- **Output**: Evaluation metrics (MAE, RMSE, R², etc.)
- **Logic**: Reuse `autocalibration/ops/evaluation.py`

### `aggregate_flowdata_with_reference_op`

- **Input**: Flow estimations, references
- **Output**: Aggregated DataFrame for analysis
- **Logic**: Reuse existing aggregation logic

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/autocalibration/ops/testing.py`
- [ ] Import 8 ops from Phase 6 `autocalibration/ops/inference.py`
- [ ] Implement 3 evaluation-specific ops
- [ ] Add `job_autocalibration_test_ops` to `autocalibration/jobs.py`
- [ ] Create `AutocalibrationTestOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/autocalibration/ops/test_testing.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(autocalibration): migrate autocalibration test to op job`

______________________________________________________________________

## Notes

- Similar to Phase 6 but adds evaluation step
- Used for model validation during development
- **IMPORTANT**: Reuses most ops from Phase 6 `autocalibration/ops/inference.py`
- Only creates evaluation-specific ops in `autocalibration/ops/testing.py`
- **Dependencies**: Requires Phase 6 completion (reuses inference ops)
