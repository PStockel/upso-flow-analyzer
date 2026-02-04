# Phase 14: Flow Regime Estimation Job

**Job**: `job_flowregime_estimation` → `job_flowregime_estimation_ops`  
**Sensor Triggered**: No  
**Complexity**: Low (2 assets)

---

## Current Assets

Located in `flowanalyzer/flowregime/assets.py`:

1. `datahandler_files` - Collect datahandler result files
2. `direct_signal_magnitudes` - Estimate flow regime from magnitudes

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/flowregime/ops/job_ops.py`

---

## Op Definitions

### `collect_datahandler_files_op`
- **Input**: Config with file paths/filters
- **Output**: `list[Path]` to datahandler result files
- **Resources**: `datahandler_input_storage`

### `estimate_flow_regime_op`
- **Input**: Datahandler files, config
- **Output**: Flow regime estimations
- **Logic**: Extract direct signal magnitudes and estimate regime
- **Resources**: `output_storage`

---

## Implementation Checklist

- [ ] Create `flowregime/ops/job_ops.py`
- [ ] Implement 2 ops
- [ ] Define `job_flowregime_estimation_ops`
- [ ] Create `FlowRegimeEstimationOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests
- [ ] Run pre-commit
- [ ] Commit: `feat(flowregime): migrate flow regime estimation to op job`

---

## Notes

- Uses datahandler outputs as input
- Estimates flow regime from signal magnitudes
- Simple two-step pipeline
