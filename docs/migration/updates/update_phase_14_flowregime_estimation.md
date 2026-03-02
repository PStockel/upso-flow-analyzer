# Phase 14 Update: Flow Regime Estimation Job - Scope Clarification

**Job**: `job_flowregime_estimation` → `job_flowregime_estimation_ops`\
**Sensor Triggered**: No\
**Impact Level**: **LOW**\
**Reason**: Documentation clarification only - scope narrowed

______________________________________________________________________

## Scope Clarification

### Original Scope (Before Main Merge)

The original Phase 14 documentation covered `job_flowregime_estimation` with 2 assets:

1. `datahandler_files` - Collect datahandler result files
1. `direct_signal_magnitudes` - Estimate flow regime from magnitudes

### Updated Scope (After Main Merge)

With the introduction of new flowfeature jobs from main, Phase 14's scope is now
**narrower and more focused**:

| Component    | Phase 14 (Original)                             | Phase 14 (Updated)                                 |
| ------------ | ----------------------------------------------- | -------------------------------------------------- |
| Asset prefix | `datahandler_files`, `direct_signal_magnitudes` | `fr_datahandler_files`, `fr_direct_signals_loaded` |
| Purpose      | General flow regime estimation                  | Data preparation for flow feature pipelines        |
| Standalone   | Yes                                             | Acts as foundation for Phases 16 & 17              |

### Key Changes

1. **Asset Renaming**: Assets are now prefixed with `fr_` for consistency:

   - `datahandler_files` → `fr_datahandler_files`
   - `direct_signal_magnitudes` → `fr_direct_signals_loaded`

1. **Partitioning Added**: Assets now use `flowfeature_sensor_partitions`:

   ```python
   partitions_def = flowfeature_sensor_partitions
   ```

1. **Shared Ops**: Phase 14 ops become shared ops for Phases 16 and 17

______________________________________________________________________

## Ops Already Created

The ops for Phase 14 have been partially implemented in the codebase:

**File**: `flowanalyzer/flowregime/ops/estimation.py`

```python
# These ops exist and are shared with Phases 16 and 17


@op(required_resource_keys={"datahandler_input_storage", "output_storage", "set_configuration"})
def collect_datahandler_files_op(
    context: OpExecutionContext,
    config: EmatSensorFilesConfig,
) -> list[EmatSensorDataFile]:
    """Collect datahandler output files."""
    ...


@op(required_resource_keys={"set_configuration"})
def extract_direct_signal_magnitudes_op(
    context: OpExecutionContext,
    datahandler_files: list[EmatSensorDataFile],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract direct signal magnitudes from datahandler files."""
    ...
```

______________________________________________________________________

## Updated Relationship with Other Phases

```
Phase 14 (Flow Regime Estimation)
├── collect_datahandler_files_op (shared)
├── extract_direct_signal_magnitudes_op (shared)
└── [additional estimation ops if needed]
    │
    ├──> Phase 16 (Flow Feature Fitting) - imports shared ops
    │    └── fit_flowfeature_model_op
    │
    └──> Phase 17 (Flow Feature Inference) - imports shared ops
         ├── load_flowfeature_model_op
         └── predict_flowfeatures_op
```

______________________________________________________________________

## Implementation Notes

### What Remains for Phase 14

1. **Verify existing ops** work correctly in isolation
1. **Create job wrapper** `job_flowregime_estimation_ops` if standalone execution is needed
1. **Document** that Phase 14 ops are shared with Phases 16 & 17

### Partitioning Consideration

The assets use dynamic partitions (`flowfeature_sensor_partitions`), but Phase 14's
standalone job may not need partitioning if it's just for data exploration/testing.

Consider:

- Keep partitioning for consistency with Phases 16 & 17
- Or create a non-partitioned variant for standalone testing

______________________________________________________________________

## Updated Implementation Checklist

- [x] Ops exist in `flowanalyzer/flowregime/ops/estimation.py`
- [ ] Verify ops work with current asset implementation
- [ ] Decide if standalone `job_flowregime_estimation_ops` is needed
- [ ] Update job definition if needed
- [ ] Add to `get_job_list()` if creating standalone job
- [ ] Ensure ops are importable by Phases 16 & 17
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI

______________________________________________________________________

## Notes

- Phase 14 is now primarily a **foundation phase** for the flow feature pipeline
- Its ops are shared with Phases 16 and 17
- Consider whether a standalone job is necessary, or if data preparation
  should only happen as part of Phases 16/17
- The ops are already implemented and should be verified, not recreated
