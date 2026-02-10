# Phase 9: Preprocess Gaslift Job

**Job**: `job_preprocess_gaslift` → `job_preprocess_gaslift_ops`\
**Sensor Triggered**: No\
**Complexity**: Low (3 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/preprocess_gaslift/assets.py`:

Uses `AssetSelection.groups("Preprocessing_Gaslift")`:

1. `gaslift_raw` - Load raw gaslift data
1. `gaslift_time_aligned` - Align timestamps
1. `gaslift_output` - Save processed gaslift data

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/preprocess_gaslift/ops/preprocessing.py`

**Jobs**: `flowanalyzer/preprocess_gaslift/jobs.py`

______________________________________________________________________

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

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/preprocess_gaslift/ops/preprocessing.py`
- [ ] Implement 3 ops
- [ ] Create `flowanalyzer/preprocess_gaslift/jobs.py`
- [ ] Define `job_preprocess_gaslift_ops` in jobs.py
- [ ] Create `PreprocessGasliftOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/preprocess_gaslift/ops/test_preprocessing.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(gaslift): migrate preprocess gaslift to op job`

______________________________________________________________________

## Notes

- Similar structure to Phase 8
- Simpler pipeline (fewer steps)
- Used for gaslift well data processing
