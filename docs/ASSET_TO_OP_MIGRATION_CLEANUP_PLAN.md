# Asset to Op Migration Cleanup Plan

## Overview

This document outlines the **Phase 2 cleanup strategy** for the upso-flow-analyzer repository after all 16 op-based jobs have been successfully implemented and tested. The cleanup removes obsolete asset-based infrastructure, renames `_ops` suffixes, and separates Dagster operations from core business logic.

**Status**: All 16 op-based jobs are implemented ✅\
**Goal**: Complete cleanup to finalize the asset-to-op migration

______________________________________________________________________

## Cleanup Scope

### What Gets Removed/Changed

1. **14 asset jobs** defined via `define_asset_job()` in `definitions.py`
1. **20 asset files** (`assets*.py`) across 9 domains
1. **16 `_ops` suffixes** from job names (functions, constants, strings)
1. **121 `_ops` references** across 23 files + 1 config YAML rename
1. **24 pure core logic files** moved from `ops/` to `core/` subdirectories
1. **2 mixed files** split: ops stay in `ops/`, core logic moves to `core/`
1. **Test files restructured** to mirror the `core/` directory layout
1. **2 OpConfig class names** updated to remove `Op` infix

### What Stays Unchanged

- **All 55 `@op` function names** (already use correct `_op` singular suffix)
- **Module filenames** `model_ops.py` and `sensor_ops.py` (descriptive names)
- **Non-ops Jobnames constants** used as directory path segments (prevents data migration)
- **All core business logic** (classes and functions just move location, no code changes)

______________________________________________________________________

## Execution Strategy

### Cluster-Based Approach

The cleanup is organized into **8 execution clusters** based on dependency relationships to avoid partial/dangling removals:

| Cluster | Scope               | Phases     | Key Actions                                     |
| ------- | ------------------- | ---------- | ----------------------------------------------- |
| **0**   | Pre-cleanup         | -          | Rename `OpConfig` classes                       |
| **1**   | Standalone          | 2, 8, 9    | Remove assets, rename `_ops`, separate ops/core |
| **2**   | Fingerprint/Export  | 3, 4, 14   | Same + migrate 2 asset test files               |
| **3**   | Autocalibration     | 5, 6, 7    | Same + delete 4 shared asset files              |
| **4**   | Emlichheim          | 11, 12     | Same + delete shared asset files                |
| **5**   | Features/Flowregime | 13, 15, 16 | Same + rename config YAML                       |
| **6**   | Ops-only            | 1, 10      | Just `_ops` suffix removal                      |
| **7**   | Infrastructure      | -          | Remove `get_assets_list()`, clean imports       |

### Commit & Test Strategy

- **One commit per cluster** (8 total commits)
- **Run full test suite** after each cluster
- **Move test files** to mirror `core/` structure

______________________________________________________________________

## Detailed Cluster Plans

### Cluster 0: Pre-cleanup (OpConfig Renaming)

> **Detailed plan:** [migration/cleanup/cluster_0_opconfig_renaming.md](migration/cleanup/cluster_0_opconfig_renaming.md)

**Files to modify:**

- `flowanalyzer/datasets/configs.py` - Rename `DatasetGenerationOpConfig` → `DatasetGenerationConfig`
- `flowanalyzer/backbone/configs.py` - Rename `BackboneTrainingOpConfig` → `BackboneTrainingConfig`

**Actions:**

1. Update class names in config files
1. Update all imports of these classes across the codebase
1. Run tests to verify config changes

______________________________________________________________________

### Cluster 1: Standalone Phases (2, 8, 9)

> **Detailed plan:** [migration/cleanup/cluster_1_standalone.md](migration/cleanup/cluster_1_standalone.md)

**Phases:** Backbone Training (2), Preprocess Reference (8), Preprocess Gaslift (9)

**Asset jobs to remove from `definitions.py`:**

- `job_backbone_training` (lines 177-188)
- `job_preprocess_reference` (lines 309-320)
- `job_preprocess_gaslift` (lines 321-339)

**Asset files to delete:**

- `flowanalyzer/backbone/assets.py`
- `flowanalyzer/preprocess_reference/assets.py`
- `flowanalyzer/preprocess_gaslift/assets.py`

**`_ops` suffix removal (16 sites):**

- `flowanalyzer/utils/filenames.py` - 6 Jobnames constants + strings
- `flowanalyzer/definitions.py` - 6 job function imports + references
- `flowanalyzer/backbone/jobs.py` - 4 job function names + decorator names
- Job files: `preprocess_reference/jobs.py`, `preprocess_gaslift/jobs.py`
- Test files: update imports and hardcoded strings

**Ops/core separation:**

- `backbone/ops/` - Move 2 core logic files to `backbone/core/`
- `preprocess_reference/ops/` - Move 6 core logic files to `preprocess_reference/core/`
- `preprocess_gaslift/ops/` - No separation needed (pure ops)
- Update test files to mirror structure

______________________________________________________________________

### Cluster 2: Fingerprint + Export (3, 4, 14)

> **Detailed plan:** [migration/cleanup/cluster_2_fingerprint_export.md](migration/cleanup/cluster_2_fingerprint_export.md)

**Phases:** Fingerprint Fitting (3), Fingerprint Inference (4), FP Model Export (14)

**Shared asset files (delete after ALL phases done):**

- `flowanalyzer/fingerprint/assets.py` - shared by phases 3, 4, 14

**Asset jobs to remove:**

- `job_fingerprint_fitting` (lines 133-144)
- `job_fingerprint_inference` (lines 146-155)
- `job_fp_model_export_onnx` (lines 275-294)

**Asset files to delete:**

- `flowanalyzer/fingerprint/assets_fitting.py`
- `flowanalyzer/fingerprint/assets_inference.py`
- `flowanalyzer/export/assets_preparation.py`
- `flowanalyzer/export/assets_encoder.py`
- `flowanalyzer/export/assets_decoder.py`

**Asset test migration:**

- `tests/unit/fingerprint/test_assets_fitting.py` → migrate to ops tests, then delete
- `tests/unit/fingerprint/test_assets_inference.py` → migrate to ops tests, then delete

**`_ops` suffix removal (31 sites):**

- Fingerprint jobs, export jobs, sensor references, test files, runtime logic

**Ops/core separation:**

- `fingerprint/ops/` - Move 5 core logic files to `fingerprint/core/`
- `export/ops/` - Move 1 core logic file to `export/core/`
- Handle 1 mixed file: `fingerprint/ops/fitting.py` (split helper function to core)

______________________________________________________________________

### Cluster 3: Autocalibration (5, 6, 7)

> **Detailed plan:** [migration/cleanup/cluster_3_autocalibration.md](migration/cleanup/cluster_3_autocalibration.md)

**Phases:** AC Train (5), AC Inference (6), AC Test (7)

**Shared asset files (delete after ALL 3 phases done):**

- `flowanalyzer/autocalibration/assets.py` - shared by 5, 6, 7
- `flowanalyzer/autocalibration/assets_train.py` - shared by 5, 7
- `flowanalyzer/autocalibration/assets_inference.py` - shared by 6, 7
- `flowanalyzer/autocalibration/assets_eval.py` - phase 7 only

**Asset jobs to remove:**

- `job_autocalibration_train` (lines 232-249)
- `job_autocalibration_inference` (lines 250-257)
- `job_autocalibration_test` (lines 258-265)

**`_ops` suffix removal (21 sites):**

- Autocalibration jobs, sensor references, runtime logic checks

**Ops/core separation:**

- `autocalibration/ops/` - Move 12 core logic files (+ preprocessing subdir) to `core/`
- Handle 1 mixed file: `inference.py` (split `_save_inference_results` helper to core)

______________________________________________________________________

### Cluster 4: Emlichheim (11, 12)

> **Detailed plan:** [migration/cleanup/cluster_4_emlichheim.md](migration/cleanup/cluster_4_emlichheim.md)

**Phases:** Emlichheim Fitting (11), Emlichheim Inference (12)

**Shared asset files:**

- `flowanalyzer/emlichheim/assets.py` - shared by 11, 12

**Asset jobs to remove:**

- `job_emlichheim_fitting` (lines 266-273)
- `job_emlichheim_inference` (lines 274-284)

**`_ops` suffix removal (11 sites):**

- Emlichheim jobs, sensor references

**Ops/core separation:**

- `emlichheim/ops/` - Move 2 core logic files to `emlichheim/core/`

______________________________________________________________________

### Cluster 5: Features + Flowregime (13, 15, 16)

> **Detailed plan:** [migration/cleanup/cluster_5_features_flowregime.md](migration/cleanup/cluster_5_features_flowregime.md)

**Phases:** Features/Datahandler (13), Flowfeature Fitting (15), Flowfeature Inference (16)

**Asset jobs to remove:**

- `job_datahandler_emulation` (lines 212-231)
- `job_flowfeature_fitting` (lines 300-308)
- No asset job for phase 16 (ops-only)

**Asset files to delete:**

- `flowanalyzer/features/assets.py`
- `flowanalyzer/flowregime/assets.py` - shared by 15, 16
- `flowanalyzer/flowregime/assets_fitting.py`
- `flowanalyzer/flowregime/assets_inference.py`

**Config YAML handling:**

- Rename: `configs/jobs/flowregime/62_job_flowfeature_inference_ops.yaml` → `62_job_flowfeature_inference.yaml`
- Delete: `configs/jobs/flowregime/62_job_flowfeature_inference.yaml` (asset version)

**`_ops` suffix removal (15 sites):**

- Features jobs, flowregime jobs, sensor references, YAML filename

**Ops/core separation:**

- `features/ops/` - Move 2 core logic files to `features/core/`
- `flowregime/ops/` - Move 1 core logic file to `flowregime/core/`

______________________________________________________________________

### Cluster 6: Ops-only Phases (1, 10)

> **Detailed plan:** [migration/cleanup/cluster_6_ops_only.md](migration/cleanup/cluster_6_ops_only.md)

**Phases:** Dataset Generation (1), Pretrained Backbone (10)

**Note:** These phases never had asset counterparts - only ops versions exist

**`_ops` suffix removal only:**

- Dataset generation job (4 sites)
- Pretrained backbone job (5 sites)
- No asset files to delete
- No ops/core separation needed

______________________________________________________________________

### Cluster 7: Final Infrastructure Cleanup

> **Detailed plan:** [migration/cleanup/cluster_7_infrastructure.md](migration/cleanup/cluster_7_infrastructure.md)

**Remove asset infrastructure:**

- Delete `get_assets_list()` function from `definitions.py` (lines 400-485)
- Remove asset imports from `definitions.py` (lines 1-131)
- Remove asset list from `Definitions()` instantiation (line 503)

**Clean up orphaned Jobnames constants:**

- Remove any non-ops Jobnames constants that are no longer referenced
- Keep constants used as directory path segments

**Final verification:**

- Ensure all tests pass
- Verify Dagster UI shows only ops jobs
- Confirm no asset jobs remain

______________________________________________________________________

## Ops/Core File Classification

### Files Moving from `ops/` to `core/`

| Domain               | Files Moving              | Mixed Files (Split)               | Stay in ops/ |
| -------------------- | ------------------------- | --------------------------------- | ------------ |
| autocalibration      | 12 files + preprocessing/ | inference.py (1 helper)           | 3 ops files  |
| backbone             | 2 files                   | -                                 | 3 ops files  |
| fingerprint          | 5 files                   | fitting.py (1 helper + exception) | 3 ops files  |
| datasets             | 2 files                   | preprocessing.py (1 function)     | 2 ops files  |
| emlichheim           | 2 files                   | -                                 | 2 ops files  |
| features             | 2 files                   | -                                 | 1 ops file   |
| export               | 1 file                    | -                                 | 1 ops file   |
| flowregime           | 1 file                    | -                                 | 3 ops files  |
| preprocess_reference | 6 files                   | -                                 | 1 ops file   |

**Total:** 24 pure core logic files + 3 helpers from mixed files = 27 files moving

### Test File Restructuring

Test files that test core logic files will move to mirror the production structure:

- `tests/unit/<domain>/ops/test_<core_file>.py` → `tests/unit/<domain>/core/test_<core_file>.py`
- Tests for ops stay in `tests/unit/<domain>/ops/`

______________________________________________________________________

## `_ops` Suffix Removal Summary

**Total occurrences:** 121 across 23 files + 1 YAML rename

| Category               | Count | Examples                                      |
| ---------------------- | ----- | --------------------------------------------- |
| Jobnames constants     | 16    | `fingerprint_fitting_ops: str = "..."`        |
| Jobnames string values | 16    | `"00_job_fingerprint_fitting_ops"`            |
| Job function names     | 32    | `def job_fingerprint_fitting_ops():`          |
| Job imports            | 31    | `from ... import job_..._ops`                 |
| Sensor references      | 8     | `job_name=Jobnames.fingerprint_inference_ops` |
| Test references        | 23    | Test imports and hardcoded strings            |
| Runtime logic          | 4     | `context.job_name == Jobnames..*_ops`         |
| Docstrings             | 7     | Function documentation                        |
| Config YAML            | 1     | Filename rename                               |

______________________________________________________________________

## Risk Mitigation

### Safety Measures

- **Test after each cluster** to catch issues early
- **Preserve exception chains** when updating error handling
- **Maintain exact function and class signatures** when moving files
- **Keep import paths absolute** when restructuring

### Rollback Plan

- Each cluster is a separate commit
- Git revert specific clusters if issues arise
- All original asset infrastructure preserved in git history

### Validation Checklist

After each cluster:

- [ ] All tests pass (`poe test`)
- [ ] Pre-commit hooks pass (`uv run pre-commit run --all-files`)
- [ ] Dagster UI loads without errors
- [ ] No import errors in Python environment

Final validation:

- [ ] Asset jobs completely removed
- [ ] All `_ops` suffixes removed
- [ ] Core logic properly separated from ops
- [ ] Test structure mirrors production structure
- [ ] All 4 sensors reference correct job names

______________________________________________________________________

## Post-Cleanup Benefits

1. **Clean job names**: No more `_ops` suffixes cluttering the interface
1. **Clear separation**: Core business logic in `core/`, Dagster ops in `ops/`
1. **Simplified definitions**: Only ops infrastructure, no asset boilerplate
1. **Consistent structure**: All 16 jobs follow identical patterns
1. **Maintainable codebase**: Core logic files can be imported and tested independently

______________________________________________________________________

## Execution Timeline

Estimated time per cluster:

- **Cluster 0**: 30 minutes (config renames)
- **Clusters 1-5**: 45-60 minutes each (asset removal + ops/core separation)
- **Cluster 6**: 20 minutes (suffix removal only)
- **Cluster 7**: 30 minutes (infrastructure cleanup)

**Total estimated time**: 5-6 hours

Each cluster includes:

1. Code modifications
1. Test execution and verification
1. Pre-commit hook validation
1. Git commit with descriptive message

______________________________________________________________________

## Dependencies Between Clusters

- **Clusters 1-6** can be executed in any order (independent)
- **Cluster 7** must be last (removes shared infrastructure)
- **Cluster 0** should be first (config classes used by multiple domains)

The cluster design ensures no partial states where shared files are deleted before all dependent phases are cleaned up.
