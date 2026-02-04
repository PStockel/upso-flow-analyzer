# Phase 9: Preprocess Gaslift Job

**Job**: `job_preprocess_gaslift` → `job_preprocess_gaslift_ops`  
**Sensor Triggered**: No  
**Complexity**: Low (3 assets)

---

## Current Assets

Located in `flowanalyzer/preprocess_gaslift/assets.py`:

Uses `AssetSelection.groups("Preprocessing_Gaslift")`:

1. `gaslift_raw` - Load raw gaslift data
2. `gaslift_time_aligned` - Align timestamps
3. `gaslift_output` - Save processed gaslift data

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/preprocess_gaslift/ops/job_ops.py`

---

## Op Definitions

### `load_raw_gaslift_op`
- **Input**: Config with file paths
- **Output**: Raw gaslift DataFrame
- **Resources**: `reference_storage` or similar

### `align_time_gaslift_op`
- **Input**: Raw DataFrame
- **Output**: Time-aligned DataFrame
- **Logic**: Similar to reference time alignment

### `save_gaslift_output_op`
- **Input**: Processed DataFrame
- **Output**: Saved file path
- **Resources**: `reference_output_storage`

---

## Implementation Checklist

- [ ] Create `preprocess_gaslift/ops/job_ops.py`
- [ ] Implement 3 ops
- [ ] Define `job_preprocess_gaslift_ops`
- [ ] Create `PreprocessGasliftOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(gaslift): migrate preprocess gaslift to op job`

---

## Notes

- Similar structure to Phase 8
- Simpler pipeline (fewer steps)
- Used for gaslift well data processing
