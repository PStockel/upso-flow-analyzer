# Phase 8: Preprocess Reference Job

**Job**: `job_preprocess_reference` → `job_preprocess_reference_ops`  
**Sensor Triggered**: No  
**Complexity**: Medium (6 assets)

---

## Current Assets

Located in `flowanalyzer/preprocess_reference/assets.py`:

Uses `AssetSelection.groups("Preprocessing_Reference")`:

1. `reference_raw` - Load raw reference data
2. `reference_standardized` - Standardize column names/types
3. `reference_filtered` - Filter invalid data
4. `reference_flow_calculated` - Calculate flow from volume
5. `reference_segmented` - Segment into phases
6. `reference_time_aligned` - Align timestamps
7. `reference_output` - Save processed reference

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/preprocess_reference/ops/job_ops.py`

---

## Op Definitions

### `load_raw_reference_op`
- **Input**: Config with file paths
- **Output**: Raw pandas DataFrame
- **Resources**: `reference_storage`

### `standardize_reference_op`
- **Input**: Raw DataFrame
- **Output**: Standardized DataFrame
- **Logic**: Reuse `preprocess_reference/ops/standardize.py`

### `filter_reference_op`
- **Input**: Standardized DataFrame
- **Output**: Filtered DataFrame
- **Logic**: Reuse `preprocess_reference/ops/filter.py`

### `calculate_flow_op`
- **Input**: Filtered DataFrame
- **Output**: DataFrame with flow column
- **Logic**: Reuse `preprocess_reference/ops/calculateflow.py`

### `segment_reference_op`
- **Input**: DataFrame with flow
- **Output**: Segmented DataFrame
- **Logic**: Reuse `preprocess_reference/ops/segmentation.py`

### `align_time_reference_op`
- **Input**: Segmented DataFrame
- **Output**: Time-aligned DataFrame
- **Logic**: Reuse `preprocess_reference/ops/aligntime.py`

### `save_reference_output_op`
- **Input**: Processed DataFrame
- **Output**: Saved file path
- **Resources**: `reference_output_storage`

---

## Implementation Checklist

- [ ] Create `preprocess_reference/ops/job_ops.py`
- [ ] Implement 7 ops (heavy reuse from existing ops)
- [ ] Define `job_preprocess_reference_ops`
- [ ] Create `PreprocessReferenceOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(reference): migrate preprocess reference to op job`

---

## Notes

- Most logic already exists in `preprocess_reference/ops/`
- Focus on thin wrappers with proper typing
- Important for generating training/test data
