# Op Migration Update Report - Main Merge Integration

## Overview

This document details required updates to the asset-to-op migration plan following the merge of the `main` branch (commit `be32bc74`). The merge introduced new flowfeature jobs, a new sensor, and significant changes to the autocalibration pipeline.

**Date**: 2026-03-02\
**Merge Commit**: `be32bc74 Merge branch 'main' into feat/assets_to_ops`

______________________________________________________________________

## Impact Summary

### New Phases Required

| New Phase | Job Name                    | Sensor  | Complexity        | File                                                                               |
| --------- | --------------------------- | ------- | ----------------- | ---------------------------------------------------------------------------------- |
| 16        | `job_flowfeature_fitting`   | No      | Medium (3 assets) | [`phase_16_flowfeature_fitting.md`](./updates/phase_16_flowfeature_fitting.md)     |
| 17        | `job_flowfeature_inference` | **YES** | High (5 assets)   | [`phase_17_flowfeature_inference.md`](./updates/phase_17_flowfeature_inference.md) |

### Phases Requiring Updates

| Phase | Job Name                        | Impact Level | Description                      | File                                                                                                     |
| ----- | ------------------------------- | ------------ | -------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 5     | `job_autocalibration_train`     | **HIGH**     | +1 aggregation asset             | [`update_phase_05_autocalibration_train.md`](./updates/update_phase_05_autocalibration_train.md)         |
| 6     | `job_autocalibration_inference` | **HIGH**     | +2 assets (aggregation + config) | [`update_phase_06_autocalibration_inference.md`](./updates/update_phase_06_autocalibration_inference.md) |
| 7     | `job_autocalibration_test`      | **MEDIUM**   | Inherits phase 6 changes         | [`update_phase_07_autocalibration_test.md`](./updates/update_phase_07_autocalibration_test.md)           |
| 14    | `job_flowregime_estimation`     | **LOW**      | Scope clarification only         | [`update_phase_14_flowregime_estimation.md`](./updates/update_phase_14_flowregime_estimation.md)         |

______________________________________________________________________

## Key Changes from Main

### 1. New Flow Feature Pipeline

Main introduced a complete flow feature analysis pipeline:

**Assets (from `flowanalyzer/flowregime/`):**

- `fr_datahandler_files` - Collect datahandler output files
- `fr_direct_signals_loaded` - Extract direct signal magnitudes
- `fr_model` - Fit FlowFeatureModel (fitting job)
- `fr_loaded_model` - Load trained model (inference job)
- `fr_flowfeature` - Generate flow features (inference job)

**Jobs (defined in `definitions.py`):**

- `job_feature_fitting` (`61_job_flowfeature_fitting`) - Partitioned fitting job
- `job_feature_inference` (`62_job_flowfeature_inference`) - Partitioned inference job

**Sensor:**

- `flowfeature_inference_sensor` - Triggers inference with dynamic partitions

**Partitions:**

- `flowfeature_sensor_partitions` - Dynamic partitions for flow regimes:
  - `slug_regime`: 1-60s periods, 1-hour window
  - `slowslug_regime`: 60s-1h periods, 12-hour window
  - `trend_regime`: 1h-48h periods, 7-day window

### 2. Autocalibration Pipeline Changes

**New Assets:**

- `ac_aggregation_parameters` - Fit aggregation parameters (train)
- `ac_embeddings_aggregation` - Aggregate embeddings (inference)
- `ac_inference_aggregation_config` - Aggregation config output (inference)

**Modified Assets:**

- `ac_embedding_references_filtered` - New filtering parameters
- `ac_aggregate_embeddings_with_reference` - Now depends on aggregation params
- `ac_embeddings_preprocessed` - Now depends on aggregated embeddings
- `ac_flow_estimations` - Now depends on inference aggregation config

**New Configurations:**

- `InferenceAggregationConfig` - Controls inference-time aggregation

### 3. Reference Filtering Updates

The `ReferencePreprocessingConfig` now includes:

- `apply_outlier_removal: bool`
- `apply_moving_average: bool`
- `filter_window_duration: int`

______________________________________________________________________

## Updated Phase Summary Table

| Phase  | Job Name                          | Sensor  | Status           | Impact                  | File                                                                           |
| ------ | --------------------------------- | ------- | ---------------- | ----------------------- | ------------------------------------------------------------------------------ |
| 1      | job_generate_dataset              | No      | Unchanged        | -                       | -                                                                              |
| 2      | job_backbone_training             | No      | Unchanged        | -                       | -                                                                              |
| 3      | job_fingerprint_fitting           | No      | Unchanged        | -                       | -                                                                              |
| 4      | job_fingerprint_inference         | **Yes** | Unchanged        | -                       | -                                                                              |
| **5**  | **job_autocalibration_train**     | No      | **NEEDS UPDATE** | +1 asset (aggregation)  | [`update_phase_05...`](./updates/update_phase_05_autocalibration_train.md)     |
| **6**  | **job_autocalibration_inference** | **Yes** | **NEEDS UPDATE** | +2 assets (aggregation) | [`update_phase_06...`](./updates/update_phase_06_autocalibration_inference.md) |
| **7**  | **job_autocalibration_test**      | No      | **NEEDS UPDATE** | Inherits phase 6        | [`update_phase_07...`](./updates/update_phase_07_autocalibration_test.md)      |
| 8      | job_preprocess_reference          | No      | Unchanged        | -                       | -                                                                              |
| 9      | job_preprocess_gaslift            | No      | Unchanged        | -                       | -                                                                              |
| 10     | job_pretrained_backbone           | No      | Unchanged        | -                       | -                                                                              |
| 11     | job_emlichheim_fitting            | No      | Unchanged        | -                       | -                                                                              |
| 12     | job_emlichheim_inference          | **Yes** | Unchanged        | -                       | -                                                                              |
| 13     | job_datahandler_emulation         | No      | Unchanged        | -                       | -                                                                              |
| **14** | **job_flowregime_estimation**     | No      | Clarify scope    | Doc update only         | [`update_phase_14...`](./updates/update_phase_14_flowregime_estimation.md)     |
| 15     | job_fp_model_export_onnx          | No      | Unchanged        | -                       | -                                                                              |
| **16** | **job_flowfeature_fitting**       | No      | **NEW PHASE**    | 3 assets                | [`phase_16...`](./updates/phase_16_flowfeature_fitting.md)                     |
| **17** | **job_flowfeature_inference**     | **Yes** | **NEW PHASE**    | 5 assets + sensor       | [`phase_17...`](./updates/phase_17_flowfeature_inference.md)                   |

______________________________________________________________________

## Timeline Impact

| Metric                      | Original    | Updated         |
| --------------------------- | ----------- | --------------- |
| Total Phases                | 15          | 17              |
| Estimated Time              | 20-25 hours | 26-32 hours     |
| Sensor-Triggered Jobs       | 3           | 4               |
| New Phases                  | -           | +2 (16, 17)     |
| Phase Updates               | -           | 4 (5, 6, 7, 14) |
| Additional Time for Updates | -           | ~4-6 hours      |

______________________________________________________________________

## Shared Ops Updates

### New Shared Ops Required

| Op Name                               | Created In | Used In    | Location                                        |
| ------------------------------------- | ---------- | ---------- | ----------------------------------------------- |
| `collect_datahandler_files_op`        | Phase 14   | 14, 16, 17 | `flowanalyzer/flowregime/ops/estimation.py`     |
| `extract_direct_signal_magnitudes_op` | Phase 14   | 14, 16, 17 | `flowanalyzer/flowregime/ops/estimation.py`     |
| `fit_aggregation_parameters_op`       | Phase 5    | 5          | `flowanalyzer/autocalibration/ops/training.py`  |
| `aggregate_embeddings_inference_op`   | Phase 6    | 6, 7       | `flowanalyzer/autocalibration/ops/inference.py` |

### Existing Shared Ops (Unchanged)

| Op Name                        | Created In | Used In Phases          | Location                                        |
| ------------------------------ | ---------- | ----------------------- | ----------------------------------------------- |
| `collect_sensor_files_op`      | Phase 1    | 1, 3, 4, 11, 12, 13, 15 | `flowanalyzer/data/ops/common_ops.py`           |
| `load_sensor_configuration_op` | Phase 4    | 4, 6, 12, **17**        | `flowanalyzer/automation/ops/sensor_ops.py`     |
| AC inference ops (8 ops)       | Phase 6    | 6, 7                    | `flowanalyzer/autocalibration/ops/inference.py` |

______________________________________________________________________

## Updated Dependency Graph

```
Phase 1 (Dataset Gen) ─────┐
                            ├──> Phase 3 (FP Fitting) ───┐
                            │                             ├──> Phase 4 (FP Inference) ─┐
                            │                             │                             │
                            ├──> Phase 11 (Emlich Fit) ──┼──> Phase 12 (Emlich Infer)──┤
                            │                             │                             │
                            ├──> Phase 13 (Datahandler)  │                             │
                            │                             │                             │
                            └──> Phase 15 (ONNX Export)──┘                             │
                                                                                         │
Phase 4 (creates sensor_ops) ───────────────────────────────────────────────────────────┤
                                                                                         │
Phase 5 (AC Train) ────┐  [UPDATED: +aggregation]                                       │
                       ├──> Phase 6 (AC Inference) [UPDATED: +aggregation] ─────────────┤
                       │                            │                                    │
                       └────────────────────────────┴──> Phase 7 (AC Test) [UPDATED]    │
                                                                                         │
Phase 14 (Flow Regime) ───┐  [Creates datahandler ops]                                  │
                          ├──> Phase 16 (FF Fitting) [NEW]                              │
                          │                           │                                  │
                          └───────────────────────────┴──> Phase 17 (FF Inference) [NEW]│
                                                                                         │
All sensor-triggered jobs import from Phase 4 ←──────────────────────────────────────────┘
```

______________________________________________________________________

## Implementation Priority

### High Priority (Breaking Changes)

1. **Phase 5 Update** - Autocalibration train with aggregation parameters
1. **Phase 6 Update** - Autocalibration inference with aggregation
1. **Phase 17** - New flowfeature inference (sensor-triggered)

### Medium Priority (New Features)

4. **Phase 16** - New flowfeature fitting
1. **Phase 7 Update** - Autocalibration test (inherits phase 6)

### Low Priority (Documentation)

6. **Phase 14 Update** - Scope clarification

______________________________________________________________________

## Validation Checklist Updates

After completing all updates, verify:

- [ ] All 17 jobs migrated to ops
- [ ] All 4 sensor-triggered jobs updated:
  - [ ] `fingerprint_inference_sensor` → `job_fingerprint_inference_ops`
  - [ ] `autocalibration_inference_sensor` → `job_autocalibration_inference_ops`
  - [ ] `emlichheim_inference_sensor` → `job_emlichheim_inference_ops`
  - [ ] `flowfeature_inference_sensor` → `job_flowfeature_inference_ops` (NEW)
- [ ] Autocalibration aggregation ops implemented and tested
- [ ] Flowfeature ops implemented and tested
- [ ] Dynamic partitions work correctly for flowfeature jobs
- [ ] All tests passing (`poe test`)
- [ ] Pre-commit hooks pass

______________________________________________________________________

## Files Modified by Main Merge

Key files that changed and may require attention during op implementation:

### Autocalibration

- `flowanalyzer/autocalibration/assets_train.py` - New aggregation asset
- `flowanalyzer/autocalibration/assets_inference.py` - New aggregation multi-asset
- `flowanalyzer/autocalibration/configs.py` - New `InferenceAggregationConfig`
- `flowanalyzer/autocalibration/ops/aggregation.py` - Major changes (+780 lines)
- `flowanalyzer/autocalibration/ops/reference_filtering.py` - New filtering params

### Flowregime/Flowfeature

- `flowanalyzer/flowregime/assets.py` - Updated datahandler assets
- `flowanalyzer/flowregime/assets_fitting.py` - NEW: fr_model asset
- `flowanalyzer/flowregime/assets_inference.py` - NEW: fr_loaded_model, fr_flowfeature
- `flowanalyzer/flowregime/configs.py` - NEW: ModelConfig, FlowFeatureConfig
- `flowanalyzer/flowregime/ops/plotting.py` - NEW: log_features_plot

### Automation

- `flowanalyzer/automation/flowregime.py` - NEW: flowfeature sensor logic
- `flowanalyzer/automation/sensors.py` - NEW: flowfeature_inference_sensor

______________________________________________________________________

## Next Steps

1. Review each update document in `docs/migration/updates/`
1. Update existing op implementations for phases 5, 6, 7
1. Implement new phases 16 and 17
1. Update `Jobnames` class for new job names
1. Test all sensor-triggered jobs with concurrent execution
1. Update main migration plan document when complete
