# Cluster 4: Emlichheim (Phases 11, 12)

**Phases:** Emlichheim Fitting (11), Emlichheim Inference (12)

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

| #   | File Path                           | Lines | Purpose                                                                                               |
| --- | ----------------------------------- | ----- | ----------------------------------------------------------------------------------------------------- |
| 1   | `flowanalyzer/emlichheim/assets.py` | ~274  | 3 assets: `em_noise_cleaning_model`, `em_logged_noise_cleaning_model`, `em_doppler_signals_processed` |

______________________________________________________________________

## 2. Asset Job Definitions to Remove from definitions.py

**File:** `flowanalyzer/definitions.py`

### 2a. Asset Imports to Remove

```
Lines 61-65: from flowanalyzer.emlichheim.assets import (em_doppler_signals_processed, em_logged_noise_cleaning_model, em_noise_cleaning_model)
```

### 2b. Asset Job Definitions to Remove

```
Lines 254-261: job_emlichheim_fitting = define_asset_job(name=Jobnames.emlichheim_fitting, selection=[get_sensor_files, em_logged_noise_cleaning_model], ...)
Lines 263-272: job_emlichheim_inference = define_asset_job(name=Jobnames.emlichheim_inference, selection=[sensor_configuration, get_sensor_files, em_doppler_signals_processed, em_noise_cleaning_model], ...)
```

### 2c. Job List Entries to Remove

In `get_job_list()`:

```
Line 316: job_emlichheim_fitting,          # asset job
Line 318: job_emlichheim_inference,         # asset job
```

### 2d. Job List Entries to Rename

```
Line 317: job_emlichheim_fitting_ops       -> job_emlichheim_fitting
Line 319: job_emlichheim_inference_ops      -> job_emlichheim_inference
```

### 2e. Asset List Entries to Remove

In `get_assets_list()`:

```
Lines 412-415: # Ehmlichheim Assets
  em_doppler_signals_processed,
  em_noise_cleaning_model,
  em_logged_noise_cleaning_model,
```

### 2f. Import Renames (after \_ops suffix removal)

```
Line 66: Change import
  FROM: from flowanalyzer.emlichheim.jobs import job_emlichheim_fitting_ops, job_emlichheim_inference_ops
  TO:   from flowanalyzer.emlichheim.jobs import job_emlichheim_fitting, job_emlichheim_inference
```

______________________________________________________________________

## 3. \_ops Suffix Removal

### 3a. flowanalyzer/utils/filenames.py -- Delete \_ops Constants

| Line | Current                                                                 | Action          |
| ---- | ----------------------------------------------------------------------- | --------------- |
| 117  | `emlichheim_fitting_ops: str = "70_job_exp_emlichheim_fitting_ops"`     | **DELETE line** |
| 119  | `emlichheim_inference_ops: str = "71_job_exp_emlichheim_inference_ops"` | **DELETE line** |

**Keep:** Non-ops constants on lines 116, 118 (used as directory path segments).

### 3b. flowanalyzer/emlichheim/jobs.py -- Rename Job Functions + Decorators

| Line | Current                                   | Change To                             |
| ---- | ----------------------------------------- | ------------------------------------- |
| 26   | `name=Jobnames.emlichheim_fitting_ops,`   | `name=Jobnames.emlichheim_fitting,`   |
| 29   | `def job_emlichheim_fitting_ops():`       | `def job_emlichheim_fitting():`       |
| 43   | `name=Jobnames.emlichheim_inference_ops,` | `name=Jobnames.emlichheim_inference,` |
| 46   | `def job_emlichheim_inference_ops():`     | `def job_emlichheim_inference():`     |

### 3c. flowanalyzer/automation/sensors.py -- Update Sensor References

| Line | Current                                        | Change To                                  |
| ---- | ---------------------------------------------- | ------------------------------------------ |
| 105  | `job_name=Jobnames.emlichheim_inference_ops,`  | `job_name=Jobnames.emlichheim_inference,`  |
| 124  | `job_name = Jobnames.emlichheim_inference_ops` | `job_name = Jobnames.emlichheim_inference` |

### 3d. flowanalyzer/automation/ops/sensor_ops.py -- Update Docstrings

| Line | Current                          | Change To                    |
| ---- | -------------------------------- | ---------------------------- |
| 32   | `- job_emlichheim_inference_ops` | `- job_emlichheim_inference` |
| 68   | `- job_emlichheim_inference_ops` | `- job_emlichheim_inference` |

______________________________________________________________________

## 4. Ops/Core Separation

### 4a. File Classification

The `flowanalyzer/emlichheim/ops/` directory contains 4 Python files:

**Files WITH @op decorators (Dagster ops -- STAY in ops/):**

| #   | File           | @op count | Description                                                  |
| --- | -------------- | --------- | ------------------------------------------------------------ |
| 1   | `fitting.py`   | 2         | `fit_noise_cleaning_model_op`, `log_noise_cleaning_model_op` |
| 2   | `inference.py` | 2         | `load_noise_cleaning_model_op`, `process_doppler_signals_op` |

**Files WITHOUT dagster imports (pure core logic -- MOVE to core/):**

| #   | Current Path                | New Path                     | Description                                                                            |
| --- | --------------------------- | ---------------------------- | -------------------------------------------------------------------------------------- |
| 1   | `ops/doppler_evaluation.py` | `core/doppler_evaluation.py` | `DopplerStateData` class, `read_doppler_signals_from_hdf5`, `evaluate_doppler_signals` |
| 2   | `ops/transfer_function.py`  | `core/transfer_function.py`  | `TransferFunctionModel` class (mathematical model with fitting algorithms)             |

**Create:** `flowanalyzer/emlichheim/core/__init__.py`

______________________________________________________________________

## 5. Import Updates After Core Move

### 5a. Within Emlichheim (ops files importing core modules)

**ops/fitting.py:**

| Line    | Current                                                         | Change To                                                        |
| ------- | --------------------------------------------------------------- | ---------------------------------------------------------------- |
| (check) | `from flowanalyzer.emlichheim.ops.transfer_function import ...` | `from flowanalyzer.emlichheim.core.transfer_function import ...` |

**ops/inference.py:**

| Line    | Current                                                          | Change To                                                         |
| ------- | ---------------------------------------------------------------- | ----------------------------------------------------------------- |
| (check) | `from flowanalyzer.emlichheim.ops.doppler_evaluation import ...` | `from flowanalyzer.emlichheim.core.doppler_evaluation import ...` |

### 5b. Cross-Module Imports

| #   | File                                             | Line | Current Import                                                                    | Change To                                                                          |
| --- | ------------------------------------------------ | ---- | --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| 1   | `flowanalyzer/model/emlichheim/noisecleaning.py` | 9    | `from flowanalyzer.emlichheim.ops.doppler_evaluation import DopplerStateData`     | `from flowanalyzer.emlichheim.core.doppler_evaluation import DopplerStateData`     |
| 2   | `flowanalyzer/model/emlichheim/noisecleaning.py` | 10   | `from flowanalyzer.emlichheim.ops.transfer_function import TransferFunctionModel` | `from flowanalyzer.emlichheim.core.transfer_function import TransferFunctionModel` |
| 3   | `flowanalyzer/emlichheim/assets.py`              | 12   | `from flowanalyzer.emlichheim.ops.doppler_evaluation import ...`                  | FILE WILL BE DELETED                                                               |

### 5c. Internal Cross-Imports

Check if `doppler_evaluation.py` and `transfer_function.py` import from each other or from other ops modules. Update any internal `ops.` references to `core.`.

______________________________________________________________________

## 6. Test File Restructuring

### Test Files to Move (core logic tests)

Tests testing `doppler_evaluation.py` and `transfer_function.py` should move to `tests/unit/emlichheim/core/`:

| #   | Current Path                                                       | New Path                                                |
| --- | ------------------------------------------------------------------ | ------------------------------------------------------- |
| 1   | `tests/unit/emlichheim/ops/test_doppler_evaluation.py` (if exists) | `tests/unit/emlichheim/core/test_doppler_evaluation.py` |
| 2   | `tests/unit/emlichheim/ops/test_transfer_function.py` (if exists)  | `tests/unit/emlichheim/core/test_transfer_function.py`  |

### Test Files That Stay in ops/

Tests for `fitting.py` and `inference.py` ops stay in `tests/unit/emlichheim/ops/`.

**Create:** `tests/unit/emlichheim/core/__init__.py`

______________________________________________________________________

## Execution Order

1. **Delete asset file** (Section 1) -- remove 1 file
1. **Clean up definitions.py** (Section 2) -- remove imports, asset jobs, list entries
1. **Remove `_ops` suffixes** (Section 3) -- across 4 source files + docstrings
1. **Create `core/` directory and move files** (Section 4) -- 2 files move
1. **Update imports** (Section 5) -- 2 ops files + 1 cross-module file
1. **Restructure tests** (Section 6) -- move core test files
1. **Run tests** -- `poe test`
1. **Run pre-commit** -- `uv run pre-commit run --all-files`

______________________________________________________________________

## Risk Notes

- **Cross-module dependency:** `flowanalyzer/model/emlichheim/noisecleaning.py` imports from both core files -- must update
- **Storage path compatibility:** `Jobnames.emlichheim_inference` already equals `"71_job_exp_emlichheim_inference"`, paths preserved
- **Sensor compatibility:** The emlichheim inference sensor (lines 103-131 of sensors.py) must reference the correct job name
