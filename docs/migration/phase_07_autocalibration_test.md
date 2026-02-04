# Phase 7: Autocalibration Test Job

**Job**: `job_autocalibration_test` → `job_autocalibration_test_ops`  
**Sensor Triggered**: No  
**Complexity**: High (9 assets)

---

## Current Assets

Located in `flowanalyzer/autocalibration/`:

1. `ac_embedding_files` - Collect embedding files
2. `ac_embeddings_loaded` - Load embeddings
3. `ac_embedding_references` - Load reference data
4. `ac_load_model` - Load all models
5. `ac_embeddings_normalized` - Normalize embeddings
6. `ac_embedding_outliers` - Detect outliers
7. `ac_embeddings_preprocessed` - Preprocess embeddings
8. `ac_embeddings_temperature_corrected` - Temperature correction
9. `ac_flow_estimations` - Estimate flows
10. `ac_evaluation_results` - Evaluate against references (from `assets_eval.py`)
11. `ac_aggegate_flowdata_with_reference` - Aggregate for analysis

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/autocalibration/ops/job_ops_test.py`

---

## Op Definitions

Reuse many ops from Phase 6, add:

### `evaluate_autocalibration_op`
- **Input**: Flow estimations, reference data
- **Output**: Evaluation metrics (MAE, RMSE, R², etc.)
- **Logic**: Reuse `autocalibration/ops/evaluation.py`

### `aggregate_flowdata_with_reference_op`
- **Input**: Flow estimations, references
- **Output**: Aggregated DataFrame for analysis
- **Logic**: Reuse existing aggregation logic

---

## Implementation Checklist

- [ ] Create `autocalibration/ops/job_ops_test.py`
- [ ] Implement ops (reuse inference ops + add evaluation)
- [ ] Define `job_autocalibration_test_ops`
- [ ] Create `AutocalibrationTestOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(autocalibration): migrate autocalibration test to op job`

---

## Notes

- Similar to Phase 6 but adds evaluation step
- Used for model validation during development
- Can share many ops with Phase 6
