# Asset-to-Op Migration Branch Review Report

**Branch**: `feat/assets_to_ops`\
**Review Date**: 2026-03-04\
**PR Readiness**: **READY WITH MINOR RECOMMENDATIONS**

______________________________________________________________________

## Executive Summary

The migration from asset-based to op-based Dagster jobs is **substantially complete**. All 16 phases have op-based implementations, all 4 sensor-triggered jobs have been updated to use the `_ops` versions, and the shared ops strategy has been correctly implemented. The codebase demonstrates good code quality with consistent patterns, type hints, and documentation.

______________________________________________________________________

## Phase-by-Phase Analysis

### Phase 1: Dataset Generation (`job_generate_dataset_ops`)

| Aspect                     | Status                            | Notes                                        |
| -------------------------- | --------------------------------- | -------------------------------------------- |
| **Status**                 | COMPLETE                          |                                              |
| **Behavioral Equivalence** | Matches                           | 4 ops mirror 4 assets                        |
| **Code Quality**           | 4/5                               | Good docstrings, type hints present          |
| **Test Coverage**          | Unit tests                        | `tests/unit/datasets/ops/test_generation.py` |
| **Shared Ops**             | Creates `collect_sensor_files_op` | Used in 7 phases                             |

**Job File**: `flowanalyzer/datasets/jobs.py` (32 lines, well-structured)

______________________________________________________________________

### Phase 2: Backbone Training (`job_backbone_training_ops`)

| Aspect                     | Status   | Notes                                                      |
| -------------------------- | -------- | ---------------------------------------------------------- |
| **Status**                 | COMPLETE |                                                            |
| **Behavioral Equivalence** | Matches  | 7 assets -> 7 ops with alias pattern                       |
| **Code Quality**           | 4/5      | Good use of `@op.alias()` for repeated ops                 |
| **Test Coverage**          | Partial  | Test file exists but has TODOs for behavioral tests        |
| **Integration Test**       | Present  | `tests/integration/backbone/test_job_backbone_training.py` |

**Issue Found**: Test file `test_training.py` has commented TODO notes for missing behavioral tests.

______________________________________________________________________

### Phase 3: Fingerprint Fitting (`job_fingerprint_fitting_ops`)

| Aspect                     | Status   | Notes                                      |
| -------------------------- | -------- | ------------------------------------------ |
| **Status**                 | COMPLETE |                                            |
| **Behavioral Equivalence** | Matches  | 5 assets -> 5 ops                          |
| **Code Quality**           | 5/5      | Excellent docstrings, clean implementation |
| **Test Coverage**          | Present  | Multiple test files for ops                |
| **Uses Shared Ops**        | Yes      | `collect_sensor_files_op` from Phase 1     |

______________________________________________________________________

### Phase 4: Fingerprint Inference (`job_fingerprint_inference_ops`)

| Aspect                     | Status   | Notes                                                      |
| -------------------------- | -------- | ---------------------------------------------------------- |
| **Status**                 | COMPLETE | **Sensor-triggered**                                       |
| **Behavioral Equivalence** | Matches  | 4 assets -> 4 ops + sensor ops                             |
| **Code Quality**           | 5/5      | Excellent documentation with mode descriptions             |
| **Sensor Updated**         | Yes      | Points to `Jobnames.fingerprint_inference_ops`             |
| **Creates Shared Ops**     | Yes      | `save_sensor_configuration_op`, `empty_processed_files_op` |

**Job File**: `flowanalyzer/fingerprint/jobs.py` (77 lines)\
**Sensor File**: `flowanalyzer/automation/sensors.py:22-46`

______________________________________________________________________

### Phase 5: Autocalibration Training (`job_autocalibration_train_ops`)

| Aspect                     | Status   | Notes                                    |
| -------------------------- | -------- | ---------------------------------------- |
| **Status**                 | COMPLETE | **Main merge updates applied**           |
| **Behavioral Equivalence** | Matches  | 16 assets -> 16 ops (incl. aggregation)  |
| **Code Quality**           | 4/5      | Complex but well-organized into stages   |
| **Main Merge Updates**     | Applied  | `fit_aggregation_parameters_op` added    |
| **Test Coverage**          | Partial  | Core ops tested, some edge cases missing |

**Key Changes from Main Merge**:

- Added `fit_aggregation_parameters_op`
- Updated `filter_embedding_references_op` with new parameters
- Updated `aggregate_embeddings_with_references_op` to use `AggregationParams`
- Updated `fit_preprocessing_op` to include `log_feature_indices()`

______________________________________________________________________

### Phase 6: Autocalibration Inference (`job_autocalibration_inference_ops`)

| Aspect                     | Status   | Notes                                              |
| -------------------------- | -------- | -------------------------------------------------- |
| **Status**                 | COMPLETE | **Sensor-triggered**                               |
| **Behavioral Equivalence** | Matches  | 10 assets -> 10 ops (incl. aggregation)            |
| **Code Quality**           | 5/5      | Well-structured with clear stages                  |
| **Sensor Updated**         | Yes      | Points to `Jobnames.autocalibration_inference_ops` |
| **Main Merge Updates**     | Applied  | Aggregation inference ops included                 |

**Inference Pipeline Includes**:

- `load_aggregation_parameters_op` - loads from trained model
- `aggregate_embeddings_inference_op` - applies aggregation during inference
- Outputs `aggregation_config` for file output naming

______________________________________________________________________

### Phase 7: Autocalibration Test (`job_autocalibration_test_ops`)

| Aspect                     | Status               | Notes                                |
| -------------------------- | -------------------- | ------------------------------------ |
| **Status**                 | COMPLETE             |                                      |
| **Behavioral Equivalence** | Matches              | 13 assets -> 13 ops                  |
| **Code Quality**           | 5/5                  | Reuses inference ops correctly       |
| **Shared Ops**             | Imports from Phase 6 | Inference ops shared with Phase 6    |
| **Main Merge Updates**     | Applied              | Inherits Phase 6 aggregation changes |

______________________________________________________________________

### Phase 8: Preprocess Reference (`job_preprocess_reference_ops`)

| Aspect                     | Status   | Notes                                     |
| -------------------------- | -------- | ----------------------------------------- |
| **Status**                 | COMPLETE |                                           |
| **Behavioral Equivalence** | Matches  | 7 assets -> 7 ops                         |
| **Code Quality**           | 5/5      | Clean sequential pipeline                 |
| **Test Coverage**          | Good     | Multiple test files for preprocessing ops |

______________________________________________________________________

### Phase 9: Preprocess Gaslift (`job_preprocess_gaslift_ops`)

| Aspect                     | Status   | Notes                                                     |
| -------------------------- | -------- | --------------------------------------------------------- |
| **Status**                 | COMPLETE |                                                           |
| **Behavioral Equivalence** | Matches  | 3 assets -> 3 ops                                         |
| **Code Quality**           | 5/5      | Simple, clean implementation                              |
| **Test Coverage**          | Present  | `tests/unit/preprocess_gaslift/ops/test_preprocessing.py` |

______________________________________________________________________

### Phase 10: Pretrained Backbone (`job_register_pretrained_backbone_ops`)

| Aspect                     | Status   | Notes                          |
| -------------------------- | -------- | ------------------------------ |
| **Status**                 | COMPLETE |                                |
| **Behavioral Equivalence** | Matches  | Single op for registration     |
| **Code Quality**           | 5/5      | Simple, focused implementation |

______________________________________________________________________

### Phase 11: Emlichheim Fitting (`job_emlichheim_fitting_ops`)

| Aspect                     | Status   | Notes                                       |
| -------------------------- | -------- | ------------------------------------------- |
| **Status**                 | COMPLETE |                                             |
| **Behavioral Equivalence** | Matches  | 2 assets -> 3 ops                           |
| **Code Quality**           | 5/5      | Uses shared `collect_sensor_files_op`       |
| **Test Coverage**          | Present  | `tests/unit/emlichheim/ops/test_fitting.py` |

______________________________________________________________________

### Phase 12: Emlichheim Inference (`job_emlichheim_inference_ops`)

| Aspect                     | Status   | Notes                                         |
| -------------------------- | -------- | --------------------------------------------- |
| **Status**                 | COMPLETE | **Sensor-triggered**                          |
| **Behavioral Equivalence** | Matches  | 4 assets -> 4 ops + sensor ops                |
| **Code Quality**           | 5/5      | Follows same pattern as fingerprint inference |
| **Sensor Updated**         | Yes      | Points to `Jobnames.emlichheim_inference_ops` |
| **Failure Hook**           | Present  | Cleanup hook for temporary run folders        |

______________________________________________________________________

### Phase 13: Datahandler Emulation (`job_datahandler_emulation_ops`)

| Aspect                     | Status   | Notes                     |
| -------------------------- | -------- | ------------------------- |
| **Status**                 | COMPLETE |                           |
| **Behavioral Equivalence** | Matches  | 2 assets -> 2 ops         |
| **Code Quality**           | 5/5      | Simple, uses shared op    |
| **Uses Shared Ops**        | Yes      | `collect_sensor_files_op` |

______________________________________________________________________

### Phase 14: FP Model Export ONNX (`job_fp_model_export_onnx_ops`)

| Aspect                     | Status   | Notes                                                  |
| -------------------------- | -------- | ------------------------------------------------------ |
| **Status**                 | COMPLETE |                                                        |
| **Behavioral Equivalence** | Matches  | 13 assets -> 13 ops                                    |
| **Code Quality**           | 5/5      | Well-organized into 4 stages                           |
| **Test Coverage**          | Present  | `tests/unit/export/ops/test_onnx_export.py`            |
| **Uses Shared Ops**        | Yes      | `collect_sensor_files_op`, `load_fingerprint_model_op` |

______________________________________________________________________

### Phase 15: Flow Feature Fitting (`job_flowfeature_fitting_ops`) - **NEW**

| Aspect                     | Status   | Notes                                                                 |
| -------------------------- | -------- | --------------------------------------------------------------------- |
| **Status**                 | COMPLETE | Per docs: "Status: COMPLETED (2026-03-03)"                            |
| **Behavioral Equivalence** | Matches  | 3 assets -> 3 ops                                                     |
| **Code Quality**           | 5/5      | Clean implementation                                                  |
| **Uses Shared Ops**        | Yes      | `collect_datahandler_files_op`, `extract_direct_signal_magnitudes_op` |
| **Creates**                | Yes      | `fit_flowfeature_model_op`                                            |

______________________________________________________________________

### Phase 16: Flow Feature Inference (`job_flowfeature_inference_ops`) - **NEW**

| Aspect                     | Status   | Notes                                          |
| -------------------------- | -------- | ---------------------------------------------- |
| **Status**                 | COMPLETE | **Sensor-triggered**                           |
| **Behavioral Equivalence** | Matches  | 5 assets -> 4 ops                              |
| **Code Quality**           | 5/5      | Handles dynamic partitions correctly           |
| **Sensor Updated**         | Yes      | Points to `Jobnames.flowfeature_inference_ops` |
| **Test Coverage**          | Present  | `tests/unit/flowregime/ops/test_inference.py`  |

______________________________________________________________________

## Shared Ops Strategy Assessment

| Shared Op                             | Created In | Used In                 | Status          |
| ------------------------------------- | ---------- | ----------------------- | --------------- |
| `collect_sensor_files_op`             | Phase 1    | 1, 3, 4, 11, 12, 13, 14 | Properly shared |
| `save_sensor_configuration_op`        | Phase 4    | 4, 6, 12, 16            | Properly shared |
| `empty_processed_files_op`            | Phase 4    | 4, 6, 12, 16            | Properly shared |
| AC inference ops (8 ops)              | Phase 6    | 6, 7                    | Properly shared |
| `collect_datahandler_files_op`        | Phase 15   | 15, 16                  | Properly shared |
| `extract_direct_signal_magnitudes_op` | Phase 15   | 15, 16                  | Properly shared |

**Assessment**: The shared ops strategy is well-implemented with proper code reuse across phases.

______________________________________________________________________

## Sensor Integration Review

| Sensor                             | Job Target                               | Status  |
| ---------------------------------- | ---------------------------------------- | ------- |
| `fingerprint_inference_sensor`     | `Jobnames.fingerprint_inference_ops`     | Updated |
| `autocalibration_inference_sensor` | `Jobnames.autocalibration_inference_ops` | Updated |
| `emlichheim_inference_sensor`      | `Jobnames.emlichheim_inference_ops`      | Updated |
| `flowfeature_inference_sensor`     | `Jobnames.flowfeature_inference_ops`     | Updated |

**All 4 sensor-triggered jobs are correctly pointing to the `_ops` versions.**

______________________________________________________________________

## Code Quality Summary

### Strengths

1. **Consistent naming**: All ops follow `verb_noun_op` pattern
1. **Type hints**: Python 3.13+ syntax used throughout
1. **Google-style docstrings**: Present on all ops with Args/Returns
1. **Error handling**: Uses `from error` pattern for exception chaining
1. **Resource handling**: Consistent use of `required_resource_keys`
1. **Configuration mode**: All sensor-triggered ops correctly handle `set_configuration` mode

### Areas for Improvement

1. **Test Coverage Gaps**:

   - Backbone ops have TODOs for behavioral tests
   - Some emlichheim ops lack dedicated tests (`inference.py`, `transfer_function.py`)
   - Missing integration tests for most jobs (only backbone has one)

1. **Concurrency Tests**:

   - No explicit concurrency tests for sensor-triggered jobs
   - Recommended before production deployment

1. **Documentation**:

   - Phase docs are comprehensive but some have unchecked items
   - Could benefit from architecture diagrams

______________________________________________________________________

## Modularity Assessment

**Score: 4.5/5**

### Positive Aspects

- **Clear separation**: Each workflow has its own `ops/` directory with descriptive file names
- **Jobs centralized**: Each workflow has a `jobs.py` file importing ops
- **Shared ops isolated**: Common ops in `data/ops/` and `automation/ops/`
- **Config classes**: Properly typed with Dagster's `Config` class

### Suggestions for Improvement

1. Consider consolidating autocalibration ops (14 files in `autocalibration/ops/`) into fewer, more focused modules
1. Add `__all__` exports to op modules for explicit public API
1. Consider creating a `flowanalyzer/ops/` top-level module for truly cross-cutting ops

______________________________________________________________________

## Critical Issues

**None blocking PR merge.**

______________________________________________________________________

## Recommendations Before Merge

### High Priority

1. **Run full test suite**: `poe test` to verify all tests pass
1. **Run pre-commit**: `uv run pre-commit run --all-files`
1. **Verify Dagster UI**: Confirm all 16 jobs visible and launchable

### Medium Priority

4. **Add concurrency tests** for sensor-triggered jobs (can be post-merge)
1. **Complete backbone ops behavioral tests** (has TODOs in test file)

### Low Priority (Post-merge)

6. Add integration tests for remaining jobs
1. Update phase documentation checklists to reflect completion
1. Consider removing `_ops` suffix after full validation (per rollout strategy)

______________________________________________________________________

## Validation Checklist Status

| Item                                                 | Status              |
| ---------------------------------------------------- | ------------------- |
| All 17 jobs migrated to ops                          | Complete            |
| All 4 sensor-triggered jobs updated                  | Complete            |
| No code duplication between asset/op implementations | Complete            |
| Shared ops strategy implemented                      | Complete            |
| Main merge updates applied (Phases 5, 6, 7, 15, 16)  | Complete            |
| `Jobnames` class updated                             | Complete            |
| All tests passing                                    | Verify before merge |
| Pre-commit hooks pass                                | Run before merge    |
| Dagster UI shows all jobs                            | Verify before merge |

______________________________________________________________________

## Conclusion

The `feat/assets_to_ops` branch is **ready for PR to main** with the following status:

- **16/16 phases complete**
- **4/4 sensors updated**
- **Shared ops strategy correctly implemented**
- **Main merge changes integrated**
- **Code quality is high**

**Recommendation**: Proceed with PR after running `poe test` and `uv run pre-commit run --all-files` to ensure CI passes.

______________________________________________________________________

## Appendix: File Locations

### Job Files

| Workflow             | Job File                                    |
| -------------------- | ------------------------------------------- |
| Autocalibration      | `flowanalyzer/autocalibration/jobs.py`      |
| Backbone             | `flowanalyzer/backbone/jobs.py`             |
| Datasets             | `flowanalyzer/datasets/jobs.py`             |
| Emlichheim           | `flowanalyzer/emlichheim/jobs.py`           |
| Export               | `flowanalyzer/export/jobs.py`               |
| Features             | `flowanalyzer/features/jobs.py`             |
| Fingerprint          | `flowanalyzer/fingerprint/jobs.py`          |
| Flowregime           | `flowanalyzer/flowregime/jobs.py`           |
| Preprocess Gaslift   | `flowanalyzer/preprocess_gaslift/jobs.py`   |
| Preprocess Reference | `flowanalyzer/preprocess_reference/jobs.py` |

### Shared Ops Files

| Ops               | File                                        |
| ----------------- | ------------------------------------------- |
| Data loading      | `flowanalyzer/data/ops/loading.py`          |
| Sensor automation | `flowanalyzer/automation/ops/sensor_ops.py` |

### Definitions

- Main definitions: `flowanalyzer/definitions.py`
- Job names: `flowanalyzer/utils/filenames.py`
