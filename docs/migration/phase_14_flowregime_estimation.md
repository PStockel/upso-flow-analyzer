# Phase 14: Flow Regime Estimation Job

**Job**: `job_flowregime_estimation` → `job_flowregime_estimation_ops`\
**Sensor Triggered**: No\
**Complexity**: Low (2 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/flowregime/assets.py`:

1. `datahandler_files` - Collect datahandler result files
1. `direct_signal_magnitudes` - Estimate flow regime from magnitudes

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/flowregime/ops/estimation.py`

**Jobs**: `flowanalyzer/flowregime/jobs.py`

______________________________________________________________________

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

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/flowregime/ops/estimation.py`
- [ ] Implement 2 ops
- [ ] Create `flowanalyzer/flowregime/jobs.py`
- [ ] Define `job_flowregime_estimation_ops` in jobs.py
- [ ] Create `FlowRegimeEstimationOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/flowregime/ops/test_estimation.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(flowregime): migrate flow regime estimation to op job`

______________________________________________________________________

## Notes

- Uses datahandler outputs as input
- Estimates flow regime from signal magnitudes
- Simple two-step pipeline
