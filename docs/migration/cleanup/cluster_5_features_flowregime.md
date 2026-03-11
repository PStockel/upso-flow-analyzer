# Cluster 5: Features + Flowregime (Phases 13, 15, 16)

**Phases:** Features/Datahandler (13), Flowfeature Fitting (15), Flowfeature Inference (16)

**Status:** Not started

______________________________________________________________________

## Table of Contents

1. [Asset Files to Delete](#1-asset-files-to-delete)
1. [Asset Job Definitions to Remove from definitions.py](#2-asset-job-definitions-to-remove-from-definitionspy)
1. [Config YAML Handling](#3-config-yaml-handling)
1. [\_ops Suffix Removal](#4-_ops-suffix-removal)
1. [Ops/Core Separation](#5-opscore-separation)
1. [Import Updates After Core Move](#6-import-updates-after-core-move)
1. [Test File Restructuring](#7-test-file-restructuring)

______________________________________________________________________

## 1. Asset Files to Delete

| #   | File Path                                     | Lines | Purpose                                                                      |
| --- | --------------------------------------------- | ----- | ---------------------------------------------------------------------------- |
| 1   | `flowanalyzer/features/assets.py`             | ~63   | `datahandler_features` asset                                                 |
| 2   | `flowanalyzer/flowregime/assets.py`           | ~91   | `fr_datahandler_files`, `fr_direct_signals_loaded` (shared by phases 15, 16) |
| 3   | `flowanalyzer/flowregime/assets_fitting.py`   | ~56   | `fr_model` asset                                                             |
| 4   | `flowanalyzer/flowregime/assets_inference.py` | ~102  | `fr_loaded_model`, `fr_flowfeature` assets                                   |

______________________________________________________________________

## 2. Asset Job Definitions to Remove from definitions.py

**File:** `flowanalyzer/definitions.py`

### 2a. Asset Imports to Remove

| Lines   | Import Statement                                                                              | Action                                 |
| ------- | --------------------------------------------------------------------------------------------- | -------------------------------------- |
| 44      | `from flowanalyzer.automation.flowregime import flowfeature_sensor_partitions`                | DELETE (only used by asset jobs below) |
| 86      | `from flowanalyzer.features.assets import datahandler_features`                               | DELETE                                 |
| 102-105 | `from flowanalyzer.flowregime.assets import (fr_datahandler_files, fr_direct_signals_loaded)` | DELETE                                 |
| 106     | `from flowanalyzer.flowregime.assets_fitting import fr_model`                                 | DELETE                                 |
| 107     | `from flowanalyzer.flowregime.assets_inference import fr_flowfeature, fr_loaded_model`        | DELETE                                 |

### 2b. Asset Job Definitions to Remove

```
Lines 219-224: # FEATURE EXTRACTION
  job_datahandler_emulation = define_asset_job(name=Jobnames.datahandler_emulation, selection=[get_sensor_files, datahandler_features], ...)

Lines 227-237: # FLOWREGIME ESTIMATION
  job_feature_fitting = define_asset_job(name=Jobnames.flowfeature_fitting, selection=[fr_datahandler_files, fr_direct_signals_loaded, fr_model], partitions_def=flowfeature_sensor_partitions, ...)

Lines 239-250: job_feature_inference = define_asset_job(name=Jobnames.flowfeature_inference, selection=[sensor_configuration, fr_datahandler_files, fr_direct_signals_loaded, fr_loaded_model, fr_flowfeature], partitions_def=flowfeature_sensor_partitions, ...)
```

### 2c. Job List Entries to Remove

In `get_job_list()`:

```
Line 320: job_datahandler_emulation,       # asset job
Line 326: job_feature_fitting,             # asset job
Line 327: job_feature_inference,            # asset job
```

### 2d. Job List Entries to Rename

```
Line 321: job_datahandler_emulation_ops    -> job_datahandler_emulation
Line 322: job_flowfeature_fitting_ops      -> job_flowfeature_fitting
Line 323: job_flowfeature_inference_ops     -> job_flowfeature_inference
```

### 2e. Asset List Entries to Remove

In `get_assets_list()`:

```
Lines 388-393: # FLOWREGIME ASSETS
  fr_datahandler_files,
  fr_model,
  fr_loaded_model,
  fr_direct_signals_loaded,
  fr_flowfeature,
Lines 394-395: # DATAHANDLER ASSETS
  datahandler_features,
```

### 2f. Import Renames (after \_ops suffix removal)

```
Line 87: Change import
  FROM: from flowanalyzer.features.jobs import job_datahandler_emulation_ops
  TO:   from flowanalyzer.features.jobs import job_datahandler_emulation

Lines 108-111: Change imports
  FROM: from flowanalyzer.flowregime.jobs import (job_flowfeature_fitting_ops, job_flowfeature_inference_ops)
  TO:   from flowanalyzer.flowregime.jobs import (job_flowfeature_fitting, job_flowfeature_inference)
```

______________________________________________________________________

## 3. Config YAML Handling

### Current State of `configs/jobs/flowregime/`

| File                                               | Type                                               | Action                                        |
| -------------------------------------------------- | -------------------------------------------------- | --------------------------------------------- |
| `61_job_flowfeature_fitting.yaml` (17 lines)       | **Asset version** -- references asset config names | DELETE                                        |
| `62_job_flowfeature_inference.yaml` (30 lines)     | **Asset version** -- references asset config names | DELETE                                        |
| `62_job_flowfeature_inference_ops.yaml` (41 lines) | **Ops version** -- references op names             | RENAME to `62_job_flowfeature_inference.yaml` |

### Config YAML for Features

| File                                                                 | Type                                                               | Action                                                                                              |
| -------------------------------------------------------------------- | ------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------- |
| `configs/jobs/features/60_job_datahandler_emulation.yaml` (20 lines) | **Asset version** -- references `get_sensor_files` (asset op name) | REWRITE for ops-job (should reference `collect_sensor_files_op`, `extract_datahandler_features_op`) |

### Missing Ops-Version YAMLs

| Phase    | Missing File                               | Action                                                                                                                                                                     |
| -------- | ------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Phase 13 | No `60_job_datahandler_emulation_ops.yaml` | Create ops YAML, then rename to `60_job_datahandler_emulation.yaml`                                                                                                        |
| Phase 15 | No `61_job_flowfeature_fitting_ops.yaml`   | Create ops YAML (with `collect_datahandler_files_op`, `extract_direct_signal_magnitudes_op`, `fit_flowfeature_model_op`), then rename to `61_job_flowfeature_fitting.yaml` |

### test_job_config.py Impact

Lines 58-66 of `tests/unit/configs/test_job_config.py` validate these YAML configs against the job definitions:

| Line  | Current                                                                                         | After Cleanup                            |
| ----- | ----------------------------------------------------------------------------------------------- | ---------------------------------------- |
| 58    | `(Jobnames.datahandler_emulation, "configs/jobs/features/60_job_datahandler_emulation.yaml")`   | Config must be rewritten for ops job     |
| 60-62 | `(Jobnames.flowfeature_fitting, "configs/jobs/flowregime/61_job_flowfeature_fitting.yaml")`     | Config must be newly created for ops job |
| 63-66 | `(Jobnames.flowfeature_inference, "configs/jobs/flowregime/62_job_flowfeature_inference.yaml")` | Works after rename of `_ops.yaml`        |

______________________________________________________________________

## 4. \_ops Suffix Removal

### 4a. flowanalyzer/utils/filenames.py -- Delete \_ops Constants

| Line | Current                                                               | Action          |
| ---- | --------------------------------------------------------------------- | --------------- |
| 121  | `datahandler_emulation_ops: str = "60_job_datahandler_emulation_ops"` | **DELETE line** |
| 123  | `flowfeature_fitting_ops: str = "61_job_flowfeature_fitting_ops"`     | **DELETE line** |
| 125  | `flowfeature_inference_ops: str = "62_job_flowfeature_inference_ops"` | **DELETE line** |

**Keep:** Non-ops constants on lines 120, 122, 124 (used as directory path segments).

### 4b. flowanalyzer/features/jobs.py -- Rename Job Function + Decorator

| Line | Current                                    | Change To                              |
| ---- | ------------------------------------------ | -------------------------------------- |
| 14   | `name=Jobnames.datahandler_emulation_ops,` | `name=Jobnames.datahandler_emulation,` |
| 17   | `def job_datahandler_emulation_ops():`     | `def job_datahandler_emulation():`     |

### 4c. flowanalyzer/flowregime/jobs.py -- Rename Job Functions + Decorators

| Line | Current                                    | Change To                              |
| ---- | ------------------------------------------ | -------------------------------------- |
| 17   | `name=Jobnames.flowfeature_fitting_ops,`   | `name=Jobnames.flowfeature_fitting,`   |
| 20   | `def job_flowfeature_fitting_ops():`       | `def job_flowfeature_fitting():`       |
| 32   | `name=Jobnames.flowfeature_inference_ops,` | `name=Jobnames.flowfeature_inference,` |
| 35   | `def job_flowfeature_inference_ops():`     | `def job_flowfeature_inference():`     |

### 4d. flowanalyzer/automation/sensors.py -- Update Sensor References

| Line | Current                                         | Change To                                   |
| ---- | ----------------------------------------------- | ------------------------------------------- |
| 79   | `job_name=Jobnames.flowfeature_inference_ops,`  | `job_name=Jobnames.flowfeature_inference,`  |
| 91   | `job_name = Jobnames.flowfeature_inference_ops` | `job_name = Jobnames.flowfeature_inference` |

### 4e. Runtime context.job_name Analysis

- `flowanalyzer/model/utils.py:246`: Uses `elif "flowfeature" in job_name.lower()` (substring match). Safe after rename -- no change needed.
- `flowanalyzer/flowregime/ops/inference.py:106,119`: Passes `context.job_name` to storage functions as directory path component. After renaming, the directory changes from `62_job_flowfeature_inference_ops` to `62_job_flowfeature_inference`. **This is an expected data path change.**

### 4f. No \_ops Strings Found in Test Files

Searched `tests/unit/features/` and `tests/unit/flowregime/` -- zero `_ops` matches in test files.

______________________________________________________________________

## 5. Ops/Core Separation

### 5a. Features Domain: `flowanalyzer/features/ops/`

| File                       | Has @op? | Classification      | Action                                            |
| -------------------------- | -------- | ------------------- | ------------------------------------------------- |
| `__init__.py`              | No       | Empty               | Keep                                              |
| `data.py` (75 lines)       | **No**   | **Pure core logic** | MOVE to `flowanalyzer/features/core/data.py`      |
| `mpfconfig.py` (46 lines)  | **No**   | **Pure core logic** | MOVE to `flowanalyzer/features/core/mpfconfig.py` |
| `extraction.py` (80 lines) | **Yes**  | Dagster op          | STAYS in ops/                                     |

**Create:** `flowanalyzer/features/core/__init__.py`

### 5b. Flowregime Domain: `flowanalyzer/flowregime/ops/`

| File                        | Has @op?        | Classification                                             | Action                                             |
| --------------------------- | --------------- | ---------------------------------------------------------- | -------------------------------------------------- |
| `__init__.py`               | No              | Empty                                                      | Keep                                               |
| `plotting.py` (52 lines)    | **No**          | **Pure core logic** (uses mlflow + matplotlib, no dagster) | MOVE to `flowanalyzer/flowregime/core/plotting.py` |
| `estimation.py` (107 lines) | **Yes** (2 ops) | Dagster ops                                                | STAYS in ops/                                      |
| `fitting.py` (64 lines)     | **Yes** (1 op)  | Dagster op                                                 | STAYS in ops/                                      |
| `inference.py` (124 lines)  | **Yes** (2 ops) | Dagster ops                                                | STAYS in ops/                                      |

**Create:** `flowanalyzer/flowregime/core/__init__.py`

______________________________________________________________________

## 6. Import Updates After Core Move

### 6a. Features Core Imports

| #   | File                                      | Line  | Current                                                                     | Change To                                                                    |
| --- | ----------------------------------------- | ----- | --------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| 1   | `flowanalyzer/features/ops/extraction.py` | 15    | `from flowanalyzer.features.ops.data import read_state_data_from_hdf5`      | `from flowanalyzer.features.core.data import read_state_data_from_hdf5`      |
| 2   | `flowanalyzer/features/ops/extraction.py` | 16    | `from flowanalyzer.features.ops.mpfconfig import fetch_mpf_config_from_api` | `from flowanalyzer.features.core.mpfconfig import fetch_mpf_config_from_api` |
| 3   | `flowanalyzer/features/assets.py`         | 15-16 | Imports from `ops.data` and `ops.mpfconfig`                                 | FILE WILL BE DELETED                                                         |

### 6b. Flowregime Core Imports

| #   | File                                          | Line | Current                                                              | Change To                                                             |
| --- | --------------------------------------------- | ---- | -------------------------------------------------------------------- | --------------------------------------------------------------------- |
| 1   | `flowanalyzer/flowregime/ops/inference.py`    | 10   | `from flowanalyzer.flowregime.ops.plotting import log_features_plot` | `from flowanalyzer.flowregime.core.plotting import log_features_plot` |
| 2   | `flowanalyzer/flowregime/assets_inference.py` | 16   | `from flowanalyzer.flowregime.ops.plotting import log_features_plot` | FILE WILL BE DELETED                                                  |

______________________________________________________________________

## 7. Test File Restructuring

### 7a. Features Tests

| File                                                    | Tests                                                | Action        |
| ------------------------------------------------------- | ---------------------------------------------------- | ------------- |
| `tests/unit/features/ops/test_extraction.py` (47 lines) | Tests `extract_datahandler_features_op` (Dagster op) | STAYS in ops/ |

**Note:** No tests exist for core files `data.py` or `mpfconfig.py`. Consider creating `tests/unit/features/core/` for future tests.

### 7b. Flowregime Tests

| File                                                       | Tests             | Action        |
| ---------------------------------------------------------- | ----------------- | ------------- |
| `tests/unit/flowregime/ops/test_estimation.py` (179 lines) | Tests Dagster ops | STAYS in ops/ |
| `tests/unit/flowregime/ops/test_fitting.py` (34 lines)     | Tests Dagster op  | STAYS in ops/ |
| `tests/unit/flowregime/ops/test_inference.py` (154 lines)  | Tests Dagster ops | STAYS in ops/ |

**Note:** No tests exist for `plotting.py`. Consider creating `tests/unit/flowregime/core/` for future tests.

### 7c. Conftest

`tests/unit/flowregime/conftest.py` (82 lines): Uses `Jobnames.datahandler_emulation` (line 71, non-ops). **No changes needed.**

### 7d. New Directories to Create

- `tests/unit/features/core/__init__.py`
- `tests/unit/flowregime/core/__init__.py`

______________________________________________________________________

## Execution Order

1. **Delete asset files** (Section 1) -- removes 4 files
1. **Clean up definitions.py** (Section 2) -- remove imports, asset jobs, list entries
1. **Handle config YAMLs** (Section 3) -- delete asset YAMLs, rename ops YAML, create missing ops YAMLs
1. **Remove `_ops` suffixes** (Section 4) -- across 4 source files
1. **Create `core/` directories and move files** (Section 5) -- 3 files move
1. **Update imports** (Section 6) -- 2 files
1. **Restructure tests** (Section 7) -- create new directories
1. **Run tests** -- `poe test`
1. **Run pre-commit** -- `uv run pre-commit run --all-files`

______________________________________________________________________

## Risk Notes

- **Missing ops YAML configs:** Phases 13 and 15 need new ops-version YAML configs created before the asset versions can be deleted. These must be validated with `test_job_config_validation`.
- **Data path change:** Flowfeature inference output directory changes from `62_job_flowfeature_inference_ops` to `62_job_flowfeature_inference`. Existing output data using the `_ops` suffix path will not be found automatically.
- **Sensor compatibility:** The flowfeature inference sensor (sensors.py:77-99) must reference the correct job name.
- **Partition handling:** `flowfeature_sensor_partitions` import (line 44) is only used by asset jobs and can be removed.
