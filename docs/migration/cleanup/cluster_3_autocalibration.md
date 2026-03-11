# Cluster 3: Autocalibration (Phases 5, 6, 7)

**Phases:** AC Train (5), AC Inference (6), AC Test (7)

**Status:** Not started

______________________________________________________________________

## Table of Contents

1. [Asset Files to Delete](#1-asset-files-to-delete)
1. [Asset Job Definitions to Remove from definitions.py](#2-asset-job-definitions-to-remove-from-definitionspy)
1. [\_ops Suffix Removal](#3-_ops-suffix-removal)
1. [Ops/Core Separation](#4-opscore-separation)
1. [Import Updates After Core Move](#5-import-updates-after-core-move)
1. [Test File Restructuring](#6-test-file-restructuring)

______________________________________________________________________

## 1. Asset Files to Delete

| #   | File Path                                          | Lines | Purpose                                                                                                                      |
| --- | -------------------------------------------------- | ----- | ---------------------------------------------------------------------------------------------------------------------------- |
| 1   | `flowanalyzer/autocalibration/assets.py`           | ~191  | 4 shared utility assets: `ac_embedding_files`, `ac_embedding_references`, `ac_embeddings_loaded`, `ac_load_embeddings_train` |
| 2   | `flowanalyzer/autocalibration/assets_train.py`     | ~462  | 13 training assets with MLflow integration                                                                                   |
| 3   | `flowanalyzer/autocalibration/assets_inference.py` | ~332  | 7 inference assets                                                                                                           |
| 4   | `flowanalyzer/autocalibration/assets_eval.py`      | ~88   | 2 evaluation assets                                                                                                          |

**Dependencies:** All 4 files are imported by `definitions.py`. No other production files import them.

______________________________________________________________________

## 2. Asset Job Definitions to Remove from definitions.py

**File:** `flowanalyzer/definitions.py`

### 2a. Asset Imports to Remove

```
Lines 4-9:   from flowanalyzer.autocalibration.assets import (ac_embedding_files, ac_embedding_references, ac_embeddings_loaded, ac_load_embeddings_train)
Lines 10-13: from flowanalyzer.autocalibration.assets_eval import (ac_aggregate_flowdata_with_reference, ac_evaluation_results)
Lines 14-22: from flowanalyzer.autocalibration.assets_inference import (ac_embedding_outliers, ac_embeddings_aggregation, ac_embeddings_normalized, ac_embeddings_preprocessed, ac_embeddings_temperature_corrected, ac_flow_estimations, ac_load_model)
Lines 23-37: from flowanalyzer.autocalibration.assets_train import (ac_aggregate_embeddings_with_reference, ac_aggregation_parameters, ..., ac_temperature_correction_model)
```

### 2b. Asset Job Definitions to Remove

```
Lines 158-179: job_autocalibration_train = define_asset_job(name=Jobnames.autocalibration_train, ...)
Lines 181-199: job_autocalibration_test = define_asset_job(name=Jobnames.autocalibration_test, ...)
Lines 201-216: job_autocalibration_inference = define_asset_job(name=Jobnames.autocalibration_inference, ...)
```

### 2c. Job List Entries to Remove

In `get_job_list()` (starts line 297):

```
Line 309: job_autocalibration_train,          # asset job
Line 313: job_autocalibration_inference,       # asset job
Line 314: job_autocalibration_test,            # asset job
```

### 2d. Job List Entries to Rename

```
Line 310: job_autocalibration_inference_ops   -> job_autocalibration_inference
Line 311: job_autocalibration_train_ops       -> job_autocalibration_train
Line 312: job_autocalibration_test_ops        -> job_autocalibration_test
```

### 2e. Asset List Entries to Remove

In `get_assets_list()` (starts line 351):

```
Lines 361-387: All autocalibration assets (26 entries)
  ac_embedding_files, ac_embeddings_loaded, ac_load_embeddings_train,
  ac_embedding_references, ac_embedding_references_filtered,
  ac_references_normalized_train, ac_aggregate_embeddings_with_reference,
  ac_aggregate_flowdata_with_reference, ac_embeddings_aggregation,
  ac_aggregation_parameters, ac_load_model, ac_preprocessing,
  ac_embeddings_preprocessed, ac_embeddings_preprocessed_train,
  ac_embeddings_normalized, ac_embedding_normalization_parameters,
  ac_embeddings_normalized_train, ac_flow_normalization_parameters,
  ac_model, ac_flow_estimations, ac_embedding_outliers,
  ac_outlier_detection_model, ac_evaluation_results,
  ac_temperature_correction_model, ac_embeddings_temperature_corrected,
  ac_embeddings_temperature_corrected_train
```

### 2f. Import Renames (after \_ops suffix removal)

```
Lines 38-42: Change imports
  FROM: from flowanalyzer.autocalibration.jobs import (job_autocalibration_inference_ops, job_autocalibration_test_ops, job_autocalibration_train_ops)
  TO:   from flowanalyzer.autocalibration.jobs import (job_autocalibration_inference, job_autocalibration_test, job_autocalibration_train)
```

______________________________________________________________________

## 3. \_ops Suffix Removal

### 3a. flowanalyzer/utils/filenames.py -- Delete \_ops Constants

| Line | Current                                                                       | Action          |
| ---- | ----------------------------------------------------------------------------- | --------------- |
| 105  | `autocalibration_train_ops: str = "20_job_autocalibration_train_ops"`         | **DELETE line** |
| 106  | `autocalibration_test_ops: str = "21_job_autocalibration_test_ops"`           | **DELETE line** |
| 108  | `autocalibration_inference_ops: str = "22_job_autocalibration_inference_ops"` | **DELETE line** |

**Keep:** Non-ops constants on lines 103, 104, 107 (used as directory path segments).

### 3b. flowanalyzer/autocalibration/jobs.py -- Rename Job Functions + Decorators

| Line | Current                                        | Change To                                  |
| ---- | ---------------------------------------------- | ------------------------------------------ |
| 46   | `name=Jobnames.autocalibration_train_ops,`     | `name=Jobnames.autocalibration_train,`     |
| 49   | `def job_autocalibration_train_ops():`         | `def job_autocalibration_train():`         |
| 113  | `name=Jobnames.autocalibration_inference_ops,` | `name=Jobnames.autocalibration_inference,` |
| 116  | `def job_autocalibration_inference_ops():`     | `def job_autocalibration_inference():`     |
| 184  | `name=Jobnames.autocalibration_test_ops,`      | `name=Jobnames.autocalibration_test,`      |
| 185  | `def job_autocalibration_test_ops():`          | `def job_autocalibration_test():`          |

### 3c. flowanalyzer/automation/sensors.py -- Update Sensor References

| Line | Current                                            | Change To                                      |
| ---- | -------------------------------------------------- | ---------------------------------------------- |
| 51   | `job_name=Jobnames.autocalibration_inference_ops,` | `job_name=Jobnames.autocalibration_inference,` |
| 71   | `job_name=Jobnames.autocalibration_inference_ops,` | `job_name=Jobnames.autocalibration_inference,` |

### 3d. flowanalyzer/autocalibration/ops/inference.py -- Runtime Job Name Check

| Line | Current                                                          | Change To                                                    |
| ---- | ---------------------------------------------------------------- | ------------------------------------------------------------ |
| 620  | `if context.job_name == Jobnames.autocalibration_inference_ops:` | `if context.job_name == Jobnames.autocalibration_inference:` |

**Context:** This controls whether inference results are saved. After the change, `Jobnames.autocalibration_inference` resolves to `"22_job_autocalibration_inference"` (same as non-ops value), maintaining compatibility with existing storage paths.

### 3e. flowanalyzer/autocalibration/ops/training.py -- Bug Fix

| Line | Current                             | Change To                       |
| ---- | ----------------------------------- | ------------------------------- |
| 89   | `Jobnames.preprocess_reference_ops` | `Jobnames.preprocess_reference` |

**Bug:** `Jobnames.preprocess_reference_ops` does NOT exist in `filenames.py`. This is a latent `AttributeError`. Fix to `Jobnames.preprocess_reference` (which equals `"10_job_preprocess_reference"`).

### 3f. flowanalyzer/automation/ops/sensor_ops.py -- Update Docstrings

| Line | Current                               | Change To                         |
| ---- | ------------------------------------- | --------------------------------- |
| 31   | `- job_autocalibration_inference_ops` | `- job_autocalibration_inference` |
| 67   | `- job_autocalibration_inference_ops` | `- job_autocalibration_inference` |

### 3g. tests/unit/configs/test_job_config.py -- Already Correct

Lines 36-47 use `Jobnames.autocalibration_train`, `Jobnames.autocalibration_test`, `Jobnames.autocalibration_inference` (non-ops). These currently resolve against asset jobs. After cleanup, the same names will resolve against the renamed ops jobs. **No changes needed.**

______________________________________________________________________

## 4. Ops/Core Separation

### 4a. File Classification

The `flowanalyzer/autocalibration/ops/` directory contains 13 Python files + 1 preprocessing subdirectory:

**Files WITH @op decorators (Dagster ops -- STAY in ops/):**

| #   | File           | @op count | Description                |
| --- | -------------- | --------- | -------------------------- |
| 1   | `training.py`  | 14        | All training pipeline ops  |
| 2   | `inference.py` | 8         | All inference pipeline ops |
| 3   | `testing.py`   | 2         | Evaluation ops             |

**Files WITHOUT dagster imports (pure core logic -- MOVE to core/):**

| #   | Current Path                     | New Path                          | Description                                  |
| --- | -------------------------------- | --------------------------------- | -------------------------------------------- |
| 1   | `ops/aggregation.py`             | `core/aggregation.py`             | Aggregation parameters and logic (669 lines) |
| 2   | `ops/evaluation.py`              | `core/evaluation.py`              | Model evaluation and metrics (431 lines)     |
| 3   | `ops/loading.py`                 | `core/loading.py`                 | Data loading utilities (109 lines)           |
| 4   | `ops/logging.py`                 | `core/logging.py`                 | MLflow logging helpers                       |
| 5   | `ops/normalization_embedding.py` | `core/normalization_embedding.py` | Embedding normalization                      |
| 6   | `ops/normalization_flow.py`      | `core/normalization_flow.py`      | Flow data normalization                      |
| 7   | `ops/outlier_detection.py`       | `core/outlier_detection.py`       | Outlier detection models                     |
| 8   | `ops/reference_filtering.py`     | `core/reference_filtering.py`     | Reference data filtering                     |
| 9   | `ops/temperature_correction.py`  | `core/temperature_correction.py`  | Temperature correction models                |
| 10  | `ops/well_filtering.py`          | `core/well_filtering.py`          | Well filtering utilities                     |

**Preprocessing subdirectory -- MOVE entire directory to core/:**

| #   | Current Path                       | New Path                            | Description                    |
| --- | ---------------------------------- | ----------------------------------- | ------------------------------ |
| 11  | `ops/preprocessing/__init__.py`    | `core/preprocessing/__init__.py`    | Package init                   |
| 12  | `ops/preprocessing/crosscorr.py`   | `core/preprocessing/crosscorr.py`   | Cross-correlation algorithms   |
| 13  | `ops/preprocessing/gramschmidt.py` | `core/preprocessing/gramschmidt.py` | Gram-Schmidt orthogonalization |

**Create:** `flowanalyzer/autocalibration/core/__init__.py` and `flowanalyzer/autocalibration/core/preprocessing/__init__.py`

### 4b. Mixed File: ops/inference.py

**File:** `flowanalyzer/autocalibration/ops/inference.py`

This file contains 8 @op functions AND a private helper function `_save_inference_results` (lines ~499-544) that is pure business logic. The helper is called only from `estimate_flows_inference_op` (line ~620).

**Splitting Strategy:**

1. Extract `_save_inference_results` to `flowanalyzer/autocalibration/core/inference_helpers.py`
1. Rename to `save_inference_results` (remove leading underscore -- it's now a public module function)
1. Update `ops/inference.py` to import from `core.inference_helpers`

______________________________________________________________________

## 5. Import Updates After Core Move

After moving 10 files + preprocessing subdirectory from `ops/` to `core/`, ALL imports of these modules must be updated.

### 5a. Imports Within Autocalibration (ops files importing core modules)

The 3 ops files (`training.py`, `inference.py`, `testing.py`) extensively import from the core modules. All `from flowanalyzer.autocalibration.ops.<module>` must become `from flowanalyzer.autocalibration.core.<module>`.

**training.py** -- imports from:

- `ops.aggregation` -> `core.aggregation`
- `ops.evaluation` -> `core.evaluation`
- `ops.loading` -> `core.loading`
- `ops.logging` -> `core.logging`
- `ops.normalization_embedding` -> `core.normalization_embedding`
- `ops.normalization_flow` -> `core.normalization_flow`
- `ops.outlier_detection` -> `core.outlier_detection`
- `ops.reference_filtering` -> `core.reference_filtering`
- `ops.temperature_correction` -> `core.temperature_correction`
- `ops.well_filtering` -> `core.well_filtering`
- `ops.preprocessing` -> `core.preprocessing`

**inference.py** -- imports from:

- `ops.aggregation` -> `core.aggregation`
- `ops.loading` -> `core.loading`
- `ops.logging` -> `core.logging`
- `ops.normalization_embedding` -> `core.normalization_embedding`
- `ops.outlier_detection` -> `core.outlier_detection`
- `ops.temperature_correction` -> `core.temperature_correction`

**testing.py** -- imports from:

- `ops.aggregation` -> `core.aggregation`
- `ops.evaluation` -> `core.evaluation`

### 5b. Cross-Module Imports (other domains importing autocalibration core)

Search for imports of `flowanalyzer.autocalibration.ops.<core_module>` in other domains:

| #   | File                                               | Import              | Change               |
| --- | -------------------------------------------------- | ------------------- | -------------------- |
| 1   | `flowanalyzer/autocalibration/assets.py`           | Various ops imports | FILE WILL BE DELETED |
| 2   | `flowanalyzer/autocalibration/assets_train.py`     | Various ops imports | FILE WILL BE DELETED |
| 3   | `flowanalyzer/autocalibration/assets_inference.py` | Various ops imports | FILE WILL BE DELETED |
| 4   | `flowanalyzer/autocalibration/assets_eval.py`      | Various ops imports | FILE WILL BE DELETED |

**Note:** The asset files are the primary consumers of core imports outside the ops files themselves. Since they are deleted, cross-module import updates are minimal.

### 5c. Internal Cross-Imports Between Core Modules

Several core modules import from each other (e.g., `aggregation.py` imports from `loading.py`). After moving, these imports change from `ops.` to `core.` prefix. Verify each moved file's imports.

______________________________________________________________________

## 6. Test File Restructuring

Check existing test files and restructure to mirror the `core/` directory:

### Test Files to Move (if they exist)

| #   | Current Path                                         | New Path                                              | Tests                  |
| --- | ---------------------------------------------------- | ----------------------------------------------------- | ---------------------- |
| -   | `tests/unit/autocalibration/ops/test_aggregation.py` | `tests/unit/autocalibration/core/test_aggregation.py` | Core aggregation logic |
| -   | `tests/unit/autocalibration/ops/test_evaluation.py`  | `tests/unit/autocalibration/core/test_evaluation.py`  | Core evaluation logic  |
| -   | `tests/unit/autocalibration/ops/test_loading.py`     | `tests/unit/autocalibration/core/test_loading.py`     | Core loading logic     |
| -   | (etc. for all core modules)                          |                                                       |                        |

### Test Files That Stay in ops/

Tests for `training.py`, `inference.py`, and `testing.py` ops stay in `tests/unit/autocalibration/ops/`.

**Create:** `tests/unit/autocalibration/core/__init__.py` and `tests/unit/autocalibration/core/preprocessing/__init__.py`

______________________________________________________________________

## Execution Order

1. **Delete asset files** (Section 1) -- removes 4 files
1. **Clean up definitions.py** (Section 2) -- remove imports, asset jobs, list entries
1. **Remove `_ops` suffixes** (Section 3) -- across 5 source files + docstrings
1. **Fix bug** (Section 3e) -- `Jobnames.preprocess_reference_ops` -> `Jobnames.preprocess_reference`
1. **Create `core/` directories and move files** (Section 4) -- 13 files move
1. **Split mixed file** (Section 4b) -- extract `_save_inference_results`
1. **Update imports** (Section 5) -- ops files + cross-module
1. **Restructure tests** (Section 6) -- move core test files
1. **Run tests** -- `poe test`
1. **Run pre-commit** -- `uv run pre-commit run --all-files`

______________________________________________________________________

## Risk Notes

- **Largest cluster** -- 13 core files + 3 ops files + preprocessing subdirectory = most complex restructuring
- **Runtime logic change** -- `inference.py:620` job name check must match the renamed job
- **Bug fix** -- `training.py:89` references non-existent `Jobnames.preprocess_reference_ops`
- **Storage path compatibility** -- `Jobnames.autocalibration_inference` already equals `"22_job_autocalibration_inference"`, so paths are preserved
- **MLflow integration** -- Extensive MLflow logging throughout; verify model tracking works after restructure
