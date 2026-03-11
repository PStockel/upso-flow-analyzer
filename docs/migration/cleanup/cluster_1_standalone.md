# Cluster 1: Standalone Phases (2, 8, 9)

**Phases:** Backbone Training (2), Preprocess Reference (8), Preprocess Gaslift (9)

**Status:** Completed ✅

______________________________________________________________________

## Table of Contents

1. [Asset Removal Status](#1-asset-removal-status)
1. [\_ops Suffix Removal Status](#2-_ops-suffix-removal-status)
1. [Ops/Core Separation Status](#3-opscore-separation-status)
1. [Test File Status](#4-test-file-status)
1. [Residual Issues](#5-residual-issues)

______________________________________________________________________

## 1. Asset Removal Status

### Asset Files: DELETED ✅

| #   | File                                          | Status  |
| --- | --------------------------------------------- | ------- |
| 1   | `flowanalyzer/backbone/assets.py`             | Deleted |
| 2   | `flowanalyzer/preprocess_reference/assets.py` | Deleted |
| 3   | `flowanalyzer/preprocess_gaslift/assets.py`   | Deleted |

### Asset Jobs in definitions.py: REMOVED ✅

- Line 131 contains comment: `# Asset job removed - using ops version only`
- No `define_asset_job()` calls exist for these three phases
- `get_assets_list()` contains no backbone, preprocess_reference, or preprocess_gaslift assets

______________________________________________________________________

## 2. \_ops Suffix Removal Status

### Design Decision: Suffixes Already Removed ✅

Unlike other migrated phases, these three phases dropped the `_ops` suffix entirely during migration:

| Constant                        | Value                           | File / Line        |
| ------------------------------- | ------------------------------- | ------------------ |
| `Jobnames.backbone_training`    | `"51_job_backbone_training"`    | `filenames.py:112` |
| `Jobnames.preprocess_reference` | `"10_job_preprocess_reference"` | `filenames.py:101` |
| `Jobnames.preprocess_gaslift`   | `"11_job_preprocess_gaslift"`   | `filenames.py:102` |

No `_ops` variants exist for these constants.

### definitions.py References: CORRECT ✅

| Line  | Import/Reference                                                              | Status  |
| ----- | ----------------------------------------------------------------------------- | ------- |
| 54-55 | `from flowanalyzer.backbone.jobs import job_backbone_training`                | Correct |
| 112   | `from flowanalyzer.preprocess_gaslift.jobs import job_preprocess_gaslift`     | Correct |
| 113   | `from flowanalyzer.preprocess_reference.jobs import job_preprocess_reference` | Correct |
| 302   | `job_backbone_training,` in `get_job_list()`                                  | Correct |
| 307   | `job_preprocess_reference,` in `get_job_list()`                               | Correct |
| 308   | `job_preprocess_gaslift,` in `get_job_list()`                                 | Correct |

______________________________________________________________________

## 3. Ops/Core Separation Status

### Backbone: SEPARATED ✅

```
flowanalyzer/backbone/
  core/
    __init__.py          # "Backbone functions for model evaluation and dataset embedding."
    evaluation.py        # evaluate_embeddings, evaluate_correlations, evaluate_stepsize, etc.
    bscandataset.py      # embed_bscan_dataset -- pure function, no Dagster dependency
  ops/
    __init__.py
    model_training.py    # train_backbone_model_op, evaluate_backbone_model_op, log_backbone_model_op
    get_dataset_data.py  # get_dataset_files_op, load_datasets_metadata_op
    registration.py      # register_pretrained_backbone_op
```

### Preprocess Reference: SEPARATED ✅

```
flowanalyzer/preprocess_reference/
  core/
    __init__.py          # "Reference preprocessing functions for data cleaning and transformation."
    aligntime.py         # align_time_reference_data, get_time_windowed_data, compute_unix_timestamp
    standardize.py       # standardize_reference_data, standardize_column_names, etc.
    filter.py            # filter_reference_data, drop_specified_columns, etc.
    calculateflow.py     # calculate_flow, calculate_flow_rate, interpolate, etc.
    segmentation.py      # segment_wells
    changepoints.py      # detect_change_points, cluster_changepoints_by_time
    constants.py         # PHASE_LIST, CONVERTERS, VALID_INTERVAL_SECONDS, etc.
    dataclasses.py       # ReferenceDataGroup, ReferenceIndicesGroup
  ops/
    __init__.py
    preprocessing.py     # 7 ops: load, align, standardize, filter, calculate_flow, segment, save
```

### Preprocess Gaslift: NO SEPARATION NEEDED ✅

```
flowanalyzer/preprocess_gaslift/
  ops/
    __init__.py
    preprocessing.py     # 3 ops (reuses core logic from preprocess_reference.core)
```

No `core/` directory -- gaslift ops import business logic directly from `preprocess_reference.core`.

______________________________________________________________________

## 4. Test File Status

### Backbone Tests

| File                                                       | Contents                                    | Status                          |
| ---------------------------------------------------------- | ------------------------------------------- | ------------------------------- |
| `tests/unit/backbone/ops/test_training.py`                 | Fixtures only + TODO comments (lines 47-53) | No behavioral tests written yet |
| `tests/integration/backbone/test_job_backbone_training.py` | 3 tests: definition, ops list, op count     | Working correctly               |

**Note:** No `tests/unit/backbone/core/` exists -- no tests for `core/evaluation.py` or `core/bscandataset.py`.

### Preprocess Reference Tests

| File                                                        | Tests                                | Status |
| ----------------------------------------------------------- | ------------------------------------ | ------ |
| `tests/unit/preprocess_reference/test_ops.py`               | 4 integration-style pipeline tests   | ✅     |
| `tests/unit/preprocess_reference/ops/test_preprocessing.py` | 8 tests (one per op + error test)    | ✅     |
| `tests/unit/preprocess_reference/ops/test_standardize.py`   | 6 tests (standardize core functions) | ✅     |
| `tests/unit/preprocess_reference/ops/test_filter.py`        | 2 tests (filter core functions)      | ✅     |
| `tests/unit/preprocess_reference/ops/test_calculateflow.py` | 5 tests (flow calculation)           | ✅     |
| `tests/unit/preprocess_reference/ops/test_aligntime.py`     | 4 tests (time alignment)             | ✅     |

**Note:** Core function tests are in `tests/unit/preprocess_reference/ops/` rather than a separate `core/` directory -- minor organizational inconsistency.

### Preprocess Gaslift Tests

| File                                                      | Tests                        | Status |
| --------------------------------------------------------- | ---------------------------- | ------ |
| `tests/unit/preprocess_gaslift/conftest.py`               | Shared fixtures              | ✅     |
| `tests/unit/preprocess_gaslift/ops/test_preprocessing.py` | 8 tests including end-to-end | ✅     |

______________________________________________________________________

## 5. Residual Issues

| #   | Severity | Location                                                           | Issue                                                                                                        | Action                                    |
| --- | -------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ | ----------------------------------------- |
| 1   | **BUG**  | `flowanalyzer/autocalibration/ops/training.py:89`                  | References `Jobnames.preprocess_reference_ops` which does NOT exist. Will cause `AttributeError` at runtime. | Change to `Jobnames.preprocess_reference` |
| 2   | Low      | `tests/integration/backbone/test_job_backbone_training.py:7,14,34` | Test function names/docstrings still say `backbone_training_ops` -- cosmetic only, tests pass correctly      | Update function names/docstrings          |
| 3   | Low      | `.github/agents/dagster_expert.agent.md:59`                        | Stale documentation references `Jobnames.preprocess_gaslift_ops`                                             | Update documentation                      |
| 4   | Info     | `tests/unit/backbone/ops/test_training.py:47-53`                   | TODO comments for behavioral tests not yet written                                                           | Write tests                               |
| 5   | Info     | No `tests/unit/backbone/core/` directory                           | Missing unit tests for backbone core functions                                                               | Create tests                              |

### Bug Detail: `Jobnames.preprocess_reference_ops`

**File:** `flowanalyzer/autocalibration/ops/training.py`, line 89:

```python
sub_directory = Path(*[Jobnames.preprocess_reference_ops, Dirnames.cleaned_reference])
```

**Problem:** `Jobnames.preprocess_reference_ops` does not exist in `flowanalyzer/utils/filenames.py`. This will cause an `AttributeError` when executed.

**Fix:** Change to `Jobnames.preprocess_reference`.

**Note:** This bug should be fixed as part of **Cluster 3** (autocalibration) since it's in the autocalibration ops code.
