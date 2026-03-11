# Cluster 7: Final Infrastructure Cleanup

**Status:** Not started

**Prerequisite:** All clusters 0-6 must be completed first.

______________________________________________________________________

## Table of Contents

1. [Remove get_assets_list() Function](#1-remove-get_assets_list-function)
1. [Remove Asset Imports](#2-remove-asset-imports)
1. [Remove Asset Job Definitions](#3-remove-asset-job-definitions)
1. [Update Definitions Instantiation](#4-update-definitions-instantiation)
1. [Remove define_asset_job Import](#5-remove-define_asset_job-import)
1. [Clean Up Orphaned Jobnames Constants](#6-clean-up-orphaned-jobnames-constants)
1. [Final Verification](#7-final-verification)

______________________________________________________________________

## 1. Remove get_assets_list() Function

**File:** `flowanalyzer/definitions.py`

**Lines 351-416:** Delete the entire `get_assets_list()` function.

After clusters 1-6 have removed all their respective asset list entries, this function should be empty or contain only the "OTHER ASSETS" entries (`sensor_configuration`, `get_sensor_files`). Since there will be no remaining asset jobs, the entire function is removed.

```python
# DELETE entirely:
def get_assets_list():
    """returns a list of all assets"""
    return [
        # ... all entries removed by clusters 1-6
        # OTHER ASSETS
        sensor_configuration,  # DELETE
        get_sensor_files,  # DELETE
    ]
```

______________________________________________________________________

## 2. Remove Asset Imports

**File:** `flowanalyzer/definitions.py`

After clusters 1-6 have removed domain-specific asset imports, verify and remove any remaining asset imports:

| Lines   | Import                                                                    | Removed By | Verify         |
| ------- | ------------------------------------------------------------------------- | ---------- | -------------- |
| 4-9     | `flowanalyzer.autocalibration.assets`                                     | Cluster 3  | Verify deleted |
| 10-13   | `flowanalyzer.autocalibration.assets_eval`                                | Cluster 3  | Verify deleted |
| 14-22   | `flowanalyzer.autocalibration.assets_inference`                           | Cluster 3  | Verify deleted |
| 23-37   | `flowanalyzer.autocalibration.assets_train`                               | Cluster 3  | Verify deleted |
| 43      | `flowanalyzer.automation.assets import sensor_configuration`              | Cluster 7  | **DELETE**     |
| 44      | `flowanalyzer.automation.flowregime import flowfeature_sensor_partitions` | Cluster 5  | Verify deleted |
| 58      | `flowanalyzer.data.assets import get_sensor_files`                        | Cluster 7  | **DELETE**     |
| 61-65   | `flowanalyzer.emlichheim.assets`                                          | Cluster 4  | Verify deleted |
| 67-84   | `flowanalyzer.export.assets_*`                                            | Cluster 2  | Verify deleted |
| 86      | `flowanalyzer.features.assets`                                            | Cluster 5  | Verify deleted |
| 88-96   | `flowanalyzer.fingerprint.assets*`                                        | Cluster 2  | Verify deleted |
| 102-107 | `flowanalyzer.flowregime.assets*`                                         | Cluster 5  | Verify deleted |

**Remaining asset imports to delete in Cluster 7:**

| Line | Import                                                            | Reason                                          |
| ---- | ----------------------------------------------------------------- | ----------------------------------------------- |
| 43   | `from flowanalyzer.automation.assets import sensor_configuration` | Only used in asset jobs and `get_assets_list()` |
| 58   | `from flowanalyzer.data.assets import get_sensor_files`           | Only used in asset jobs and `get_assets_list()` |

______________________________________________________________________

## 3. Remove Asset Job Definitions

After clusters 1-6, verify ALL `define_asset_job()` blocks have been removed:

| Lines   | Job                             | Removed By | Verify         |
| ------- | ------------------------------- | ---------- | -------------- |
| 134-144 | `job_fingerprint_fitting`       | Cluster 2  | Verify deleted |
| 146-155 | `job_fingerprint_inference`     | Cluster 2  | Verify deleted |
| 158-179 | `job_autocalibration_train`     | Cluster 3  | Verify deleted |
| 181-199 | `job_autocalibration_test`      | Cluster 3  | Verify deleted |
| 201-216 | `job_autocalibration_inference` | Cluster 3  | Verify deleted |
| 219-224 | `job_datahandler_emulation`     | Cluster 5  | Verify deleted |
| 228-237 | `job_feature_fitting`           | Cluster 5  | Verify deleted |
| 239-250 | `job_feature_inference`         | Cluster 5  | Verify deleted |
| 254-261 | `job_emlichheim_fitting`        | Cluster 4  | Verify deleted |
| 263-272 | `job_emlichheim_inference`      | Cluster 4  | Verify deleted |
| 275-294 | `job_fp_model_export_onnx`      | Cluster 2  | Verify deleted |

**No `define_asset_job()` calls should remain.**

______________________________________________________________________

## 4. Update Definitions Instantiation

**File:** `flowanalyzer/definitions.py`, line 433-438

```python
# CURRENT:
defs = Definitions(
    assets=get_assets_list(),  # REMOVE this line
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)

# AFTER:
defs = Definitions(
    resources=get_resources(),
    jobs=get_job_list(),
    sensors=get_sensors_list(),
)
```

______________________________________________________________________

## 5. Remove define_asset_job Import

**File:** `flowanalyzer/definitions.py`, line 3

```python
# CURRENT:
from dagster import Definitions, define_asset_job

# AFTER:
from dagster import Definitions
```

After all asset jobs are removed, `define_asset_job` is no longer needed.

______________________________________________________________________

## 6. Clean Up Orphaned Jobnames Constants

**File:** `flowanalyzer/utils/filenames.py`

### Constants to Investigate

After clusters 1-6 remove all `_ops` constants, check remaining non-ops constants:

| Line | Constant                       | Current Value                           | Used As Directory Path?       | Action               |
| ---- | ------------------------------ | --------------------------------------- | ----------------------------- | -------------------- |
| 95   | `fp_model_onnx_export`         | `"90_job_model_to_onnx_conversion"`     | Check                         | Keep if used as path |
| 97   | `fingerprint_fitting`          | `"00_job_fingerprint_fitting"`          | Check                         | Keep if used as path |
| 99   | `fingerprint_inference`        | `"01_job_fingerprint_inference"`        | Yes (embedding paths)         | **KEEP**             |
| 101  | `preprocess_reference`         | `"10_job_preprocess_reference"`         | Yes (cleaned reference paths) | **KEEP**             |
| 102  | `preprocess_gaslift`           | `"11_job_preprocess_gaslift"`           | Check                         | Keep if used as path |
| 103  | `autocalibration_train`        | `"20_job_autocalibration_train"`        | Check                         | Keep if used as path |
| 104  | `autocalibration_test`         | `"21_job_autocalibration_test"`         | Yes (evaluation paths)        | **KEEP**             |
| 107  | `autocalibration_inference`    | `"22_job_autocalibration_inference"`    | Yes (flow paths)              | **KEEP**             |
| 109  | `model_benchmark`              | `"40_job_model_benchmarking"`           | **No usage found**            | **DELETE**           |
| 112  | `backbone_training`            | `"51_job_backbone_training"`            | Check                         | Keep if used as path |
| 113  | `register_pretrained_backbone` | `"52_job_register_pretrained_backbone"` | Check                         | Keep if used as path |
| 115  | `feature_extraction`           | `"60_job_feature_extraction"`           | **No usage found**            | **DELETE**           |
| 116  | `emlichheim_fitting`           | `"70_job_exp_emlichheim_fitting"`       | Check                         | Keep if used as path |
| 118  | `emlichheim_inference`         | `"71_job_exp_emlichheim_inference"`     | Yes (sensor automation)       | **KEEP**             |
| 120  | `datahandler_emulation`        | `"60_job_datahandler_emulation"`        | Yes (feature paths)           | **KEEP**             |
| 122  | `flowfeature_fitting`          | `"61_job_flowfeature_fitting"`          | Check                         | Keep if used as path |
| 124  | `flowfeature_inference`        | `"62_job_flowfeature_inference"`        | Check                         | Keep if used as path |

### Constants to Delete

| Line | Constant                                                | Reason                        |
| ---- | ------------------------------------------------------- | ----------------------------- |
| 109  | `model_benchmark: str = "40_job_model_benchmarking"`    | No usage anywhere in codebase |
| 115  | `feature_extraction: str = "60_job_feature_extraction"` | No usage anywhere in codebase |

**Important:** Verify each constant before deletion by searching the entire codebase. Constants used in directory path construction (e.g., `context.job_name` used as path segments in storage operations) MUST be preserved to avoid data migration issues.

______________________________________________________________________

## 7. Final Verification

### Automated Checks

```bash
# 1. Verify no asset references remain
rg "define_asset_job|get_assets_list|assets=get_assets" --type py

# 2. Verify no _ops suffixes remain
rg "_ops\b" flowanalyzer/ --type py | grep -v "__pycache__"

# 3. Verify no asset file imports remain
rg "from flowanalyzer\..*\.assets" --type py | grep -v "__pycache__"

# 4. Run full test suite
poe test

# 5. Run pre-commit hooks
uv run pre-commit run --all-files

# 6. Verify Dagster loads correctly
uv run dagster definitions validate
```

### Manual Verification

- [ ] `definitions.py` contains ONLY ops-based infrastructure
- [ ] All 16 ops jobs appear in `get_job_list()`
- [ ] No `_ops` suffixes in any job names
- [ ] `Definitions()` instantiation has no `assets=` parameter
- [ ] All 4 sensors reference correct (non-ops) job names
- [ ] Dagster UI shows only ops jobs
- [ ] No import errors in Python environment

### Expected Final State of `get_job_list()`

After all clusters are complete, `get_job_list()` should contain exactly 16 jobs:

```python
def get_job_list():
    return [
        job_generate_dataset,  # Phase 1
        job_backbone_training,  # Phase 2
        job_fingerprint_fitting,  # Phase 3
        job_fingerprint_inference,  # Phase 4
        job_autocalibration_train,  # Phase 5
        job_autocalibration_inference,  # Phase 6
        job_autocalibration_test,  # Phase 7
        job_preprocess_reference,  # Phase 8
        job_preprocess_gaslift,  # Phase 9
        job_register_pretrained_backbone,  # Phase 10
        job_emlichheim_fitting,  # Phase 11
        job_emlichheim_inference,  # Phase 12
        job_datahandler_emulation,  # Phase 13
        job_fp_model_export_onnx,  # Phase 14
        job_flowfeature_fitting,  # Phase 15
        job_flowfeature_inference,  # Phase 16
    ]
```

______________________________________________________________________

## Execution Order

1. **Verify** all clusters 0-6 are complete
1. **Remove remaining asset imports** (Section 2) -- `sensor_configuration`, `get_sensor_files`
1. **Remove `get_assets_list()`** (Section 1)
1. **Update `Definitions()`** (Section 4) -- remove `assets=` parameter
1. **Remove `define_asset_job` import** (Section 5)
1. **Clean up orphaned Jobnames constants** (Section 6) -- delete `model_benchmark`, `feature_extraction`
1. **Run full verification** (Section 7)
1. **Run tests** -- `poe test`
1. **Run pre-commit** -- `uv run pre-commit run --all-files`
