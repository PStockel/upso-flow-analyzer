# Cluster 2: Fingerprint + Export Cleanup (Phases 3, 4, 14)

**Phases:** Fingerprint Fitting (3), Fingerprint Inference (4), FP Model Export ONNX (14)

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

These asset files are fully superseded by the ops-based jobs and should be deleted entirely.

| #   | File Path                                      | Lines | Purpose                                                                                                                     |
| --- | ---------------------------------------------- | ----- | --------------------------------------------------------------------------------------------------------------------------- |
| 1   | `flowanalyzer/fingerprint/assets.py`           | 37    | `fp_model` asset (load fingerprint model)                                                                                   |
| 2   | `flowanalyzer/fingerprint/assets_fitting.py`   | 220   | `fp_save_fitting_configs`, `fp_normalization_parameters`, `fp_model_logged` assets + `InconsistentConfigurationError` class |
| 3   | `flowanalyzer/fingerprint/assets_inference.py` | 127   | `fp_fingerprints` asset (inference pipeline)                                                                                |
| 4   | `flowanalyzer/export/assets_preparation.py`    | 248   | `ox_export_dir`, `ox_model_parameters`, `ox_model_routines`, `ox_bscans_channeled`, `ox_prepare_export` assets              |
| 5   | `flowanalyzer/export/assets_encoder.py`        | 202   | `ox_encoder`, `ox_encoder_benchmark`, `ox_embeddings`, `ox_embeddings_validation` assets                                    |
| 6   | `flowanalyzer/export/assets_decoder.py`        | 185   | `ox_decoder`, `ox_decoder_benchmark`, `ox_reconstructed_bscans` assets                                                      |

**Note:** The `InconsistentConfigurationError` class defined in `assets_fitting.py` (line 42) is duplicated in `flowanalyzer/fingerprint/ops/fitting.py` (line 31), so no code is lost.

______________________________________________________________________

## 2. Asset Job Definitions to Remove from definitions.py

**File:** `flowanalyzer/definitions.py`

### 2a. Asset Imports to Remove

Remove these import blocks:

```
Lines 67-84: Export asset imports
  from flowanalyzer.export.assets_decoder import (ox_decoder, ox_decoder_benchmark, ox_reconstructed_bscans)
  from flowanalyzer.export.assets_encoder import (ox_embeddings, ox_embeddings_validation, ox_encoder, ox_encoder_benchmark)
  from flowanalyzer.export.assets_preparation import (ox_bscans_channeled, ox_export_dir, ox_model_parameters, ox_model_routines, ox_prepare_export)

Lines 88-96: Fingerprint asset imports
  from flowanalyzer.fingerprint.assets import (fp_model)
  from flowanalyzer.fingerprint.assets_fitting import (fp_model_logged, fp_normalization_parameters, fp_save_fitting_configs)
  from flowanalyzer.fingerprint.assets_inference import fp_fingerprints
```

### 2b. Asset Job Definitions to Remove

Remove these `define_asset_job()` blocks:

```
Lines 133-144: job_fingerprint_fitting (define_asset_job)
  name=Jobnames.fingerprint_fitting, selection=[get_sensor_files, fp_save_fitting_configs, ...]

Lines 146-155: job_fingerprint_inference (define_asset_job)
  name=Jobnames.fingerprint_inference, selection=[sensor_configuration, get_sensor_files, ...]

Lines 274-294: job_fp_model_export_onnx (define_asset_job)
  name=Jobnames.fp_model_onnx_export, selection=[get_sensor_files, fp_model, ox_export_dir, ...]
```

### 2c. Job List Entries to Remove

In `get_job_list()` (starts line 297), remove these entries:

```
Line 303: job_fingerprint_fitting,        # asset job
Line 305: job_fingerprint_inference,       # asset job
Line 324: job_fp_model_export_onnx,        # asset job
```

### 2d. Job List Entries to Rename

In `get_job_list()`, rename `_ops` suffixed entries (after suffix removal from jobs.py):

```
Line 304: job_fingerprint_fitting_ops      -> job_fingerprint_fitting
Line 306: job_fingerprint_inference_ops     -> job_fingerprint_inference
Line 325: job_fp_model_export_onnx_ops     -> job_fp_model_export_onnx
```

### 2e. Asset List Entries to Remove

In `get_assets_list()` (starts line 351), remove these entries:

```
Lines 355-360: Fingerprint assets
  fp_model,
  fp_save_fitting_configs,
  fp_normalization_parameters,
  fp_model_logged,
  fp_fingerprints,

Lines 397-408: FP to ONNX export assets
  ox_export_dir,
  ox_model_parameters,
  ox_model_routines,
  ox_bscans_channeled,
  ox_prepare_export,
  ox_encoder,
  ox_decoder,
  ox_encoder_benchmark,
  ox_decoder_benchmark,
  ox_embeddings,
  ox_reconstructed_bscans,
  ox_embeddings_validation,
```

### 2f. Import Renames (after \_ops suffix removal in jobs.py)

```
Lines 98-101: Change imports
  FROM: from flowanalyzer.fingerprint.jobs import (job_fingerprint_fitting_ops, job_fingerprint_inference_ops)
  TO:   from flowanalyzer.fingerprint.jobs import (job_fingerprint_fitting, job_fingerprint_inference)

Line 85: Change import
  FROM: from flowanalyzer.export.jobs import job_fp_model_export_onnx_ops
  TO:   from flowanalyzer.export.jobs import job_fp_model_export_onnx
```

______________________________________________________________________

## 3. \_ops Suffix Removal

### 3a. flowanalyzer/utils/filenames.py — Delete \_ops Constants

The non-`_ops` constants already contain the correct target values. The `_ops` lines should be **deleted entirely**.

| Line | Current                                                                 | Action          |
| ---- | ----------------------------------------------------------------------- | --------------- |
| 96   | `fp_model_onnx_export_ops: str = "90_job_model_to_onnx_conversion_ops"` | **DELETE line** |
| 98   | `fingerprint_fitting_ops: str = "00_job_fingerprint_fitting_ops"`       | **DELETE line** |
| 100  | `fingerprint_inference_ops: str = "01_job_fingerprint_inference_ops"`   | **DELETE line** |

**Important:** Do NOT rename the non-`_ops` constants (lines 95, 97, 99) — they already have the correct values and are used as directory path segments throughout the system.

### 3b. flowanalyzer/fingerprint/jobs.py — Rename Job Functions + Decorator Names

| Line | Current                                    | Change To                              |
| ---- | ------------------------------------------ | -------------------------------------- |
| 29   | `name=Jobnames.fingerprint_fitting_ops,`   | `name=Jobnames.fingerprint_fitting,`   |
| 32   | `def job_fingerprint_fitting_ops():`       | `def job_fingerprint_fitting():`       |
| 52   | `name=Jobnames.fingerprint_inference_ops,` | `name=Jobnames.fingerprint_inference,` |
| 57   | `def job_fingerprint_inference_ops():`     | `def job_fingerprint_inference():`     |

### 3c. flowanalyzer/export/jobs.py — Rename Job Function + Decorator Name

| Line | Current                                   | Change To                             |
| ---- | ----------------------------------------- | ------------------------------------- |
| 29   | `name=Jobnames.fp_model_onnx_export_ops,` | `name=Jobnames.fp_model_onnx_export,` |
| 33   | `def job_fp_model_export_onnx_ops():`     | `def job_fp_model_export_onnx():`     |

### 3d. flowanalyzer/automation/sensors.py — Update Sensor Job References

| Line | Current                                        | Change To                                  |
| ---- | ---------------------------------------------- | ------------------------------------------ |
| 24   | `job_name=Jobnames.fingerprint_inference_ops,` | `job_name=Jobnames.fingerprint_inference,` |
| 43   | `job_name=Jobnames.fingerprint_inference_ops,` | `job_name=Jobnames.fingerprint_inference,` |

**Note:** Lines 51, 71, 79, 91, 105, 124 also reference other `_ops` Jobnames (autocalibration, flowfeature, emlichheim) but those belong to Clusters 3, 4, 5.

### 3e. flowanalyzer/fingerprint/ops/model_ops.py — Update Runtime Job Name Check

| Line | Current                                                          | Change To                                                    |
| ---- | ---------------------------------------------------------------- | ------------------------------------------------------------ |
| 65   | `if context.job_def.name == Jobnames.fingerprint_inference_ops:` | `if context.job_def.name == Jobnames.fingerprint_inference:` |

**Storage path impact:** After this change, the job name resolves to `"01_job_fingerprint_inference"` (same as the non-ops constant value). This maintains backward compatibility with existing storage paths.

### 3f. flowanalyzer/autocalibration/ops/inference.py — Update Storage Path Construction

| Line | Current                                                      | Change To                                                |
| ---- | ------------------------------------------------------------ | -------------------------------------------------------- |
| 66   | `*[Jobnames.fingerprint_inference_ops, Dirnames.embedding],` | `*[Jobnames.fingerprint_inference, Dirnames.embedding],` |

**Context:** This constructs the path to find embedding files produced by the fingerprint inference job. Since `Jobnames.fingerprint_inference` already equals `"01_job_fingerprint_inference"`, this preserves the existing directory structure.

### 3g. flowanalyzer/automation/ops/sensor_ops.py — Update Docstrings

| Line | Current                           | Change To                     |
| ---- | --------------------------------- | ----------------------------- |
| 30   | `- job_fingerprint_inference_ops` | `- job_fingerprint_inference` |
| 66   | `- job_fingerprint_inference_ops` | `- job_fingerprint_inference` |

**Note:** Lines 31-32 and 67-68 also reference `job_autocalibration_inference_ops` and `job_emlichheim_inference_ops` — those belong to Clusters 3 and 4.

### 3h. tests/unit/fingerprint/ops/test_model_ops.py — Update Hardcoded \_ops Strings

| Line | Current                                                                        | Change To                                                              |
| ---- | ------------------------------------------------------------------------------ | ---------------------------------------------------------------------- |
| 53   | `mock_jobnames.fingerprint_inference_ops = "01_job_fingerprint_inference_ops"` | `mock_jobnames.fingerprint_inference = "01_job_fingerprint_inference"` |
| 114  | `mock_jobnames.fingerprint_inference_ops = "01_job_fingerprint_inference_ops"` | `mock_jobnames.fingerprint_inference = "01_job_fingerprint_inference"` |
| 121  | `mock_job_def.name = "01_job_fingerprint_inference_ops"`                       | `mock_job_def.name = "01_job_fingerprint_inference"`                   |
| 150  | `mock_jobnames.fingerprint_inference_ops = "01_job_fingerprint_inference_ops"` | `mock_jobnames.fingerprint_inference = "01_job_fingerprint_inference"` |
| 156  | `mock_job_def.name = "00_job_fingerprint_fitting_ops"`                         | `mock_job_def.name = "00_job_fingerprint_fitting"`                     |

______________________________________________________________________

## 4. Ops/Core Separation

### 4a. Files to Move from `fingerprint/ops/` to `fingerprint/core/`

These files contain **NO Dagster imports** — they are pure business logic:

| #   | Current Path                                           | New Path                                                | Lines | Description                               |
| --- | ------------------------------------------------------ | ------------------------------------------------------- | ----- | ----------------------------------------- |
| 1   | `flowanalyzer/fingerprint/ops/cleaning.py`             | `flowanalyzer/fingerprint/core/cleaning.py`             | 149   | `clean_emat_sensor_data()` function       |
| 2   | `flowanalyzer/fingerprint/ops/sampling.py`             | `flowanalyzer/fingerprint/core/sampling.py`             | 145   | `sample_emat_sensor_data()` function      |
| 3   | `flowanalyzer/fingerprint/ops/normalization.py`        | `flowanalyzer/fingerprint/core/normalization.py`        | 296   | `BscanNormalizationParams` class          |
| 4   | `flowanalyzer/fingerprint/ops/normalizationbatched.py` | `flowanalyzer/fingerprint/core/normalizationbatched.py` | 62    | `fit_normalization_in_batches()` function |
| 5   | `flowanalyzer/fingerprint/ops/plotsensordata.py`       | `flowanalyzer/fingerprint/core/plotsensordata.py`       | 48    | Plotting utility function                 |

**Create:** `flowanalyzer/fingerprint/core/__init__.py` (empty file)

### 4b. Files to Move from `export/ops/` to `export/core/`

| #   | Current Path                               | New Path                                    | Lines | Description                   |
| --- | ------------------------------------------ | ------------------------------------------- | ----- | ----------------------------- |
| 1   | `flowanalyzer/export/ops/pytorchexport.py` | `flowanalyzer/export/core/pytorchexport.py` | 154   | `PytorchToOnnxExporter` class |

**Create:** `flowanalyzer/export/core/__init__.py` (empty file)

### 4c. Files That Stay in ops/ (Have @op Decorators)

| #   | File Path                                   | Lines | Ops Defined                                                            |
| --- | ------------------------------------------- | ----- | ---------------------------------------------------------------------- |
| 1   | `flowanalyzer/fingerprint/ops/fitting.py`   | 206   | `fit_normalization_parameters_op`, `transfer_preprocessing_configs_op` |
| 2   | `flowanalyzer/fingerprint/ops/inference.py` | 167   | `compute_fingerprints_op`                                              |
| 3   | `flowanalyzer/fingerprint/ops/model_ops.py` | 129   | `load_fingerprint_model_op`, `log_fingerprint_model_op`                |
| 4   | `flowanalyzer/export/ops/onnx_export.py`    | 726   | 13 ops for ONNX export pipeline                                        |

______________________________________________________________________

## 5. Import Updates After Core Move

All imports of moved files must be updated from `fingerprint.ops.<module>` to `fingerprint.core.<module>` (and `export.ops.<module>` to `export.core.<module>`).

### 5a. Imports of `fingerprint.ops.cleaning` (-> `fingerprint.core.cleaning`)

| #   | File                                                   | Line | Current Import                                                             |
| --- | ------------------------------------------------------ | ---- | -------------------------------------------------------------------------- |
| 1   | `flowanalyzer/fingerprint/ops/inference.py`            | 17   | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |
| 2   | `flowanalyzer/fingerprint/ops/normalizationbatched.py` | 8    | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |
| 3   | `flowanalyzer/export/ops/onnx_export.py`               | 29   | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |
| 4   | `flowanalyzer/datasets/ops/preprocessing.py`           | 24   | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |
| 5   | `flowanalyzer/fingerprint/assets_inference.py`         | 10   | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |
| 6   | `flowanalyzer/export/assets_preparation.py`            | 12   | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |
| 7   | `tests/unit/fingerprint/ops/test_cleaning.py`          | 7    | `from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data` |

**Note:** Files #5 and #6 are being deleted in Phase 1, so they need no update. Effective changes: 5 files.

### 5b. Imports of `fingerprint.ops.normalization` (-> `fingerprint.core.normalization`)

| #   | File                                                   | Line  | Current Import                                                                           |
| --- | ------------------------------------------------------ | ----- | ---------------------------------------------------------------------------------------- |
| 1   | `flowanalyzer/fingerprint/ops/fitting.py`              | 24    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 2   | `flowanalyzer/fingerprint/ops/inference.py`            | 18    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 3   | `flowanalyzer/fingerprint/ops/normalizationbatched.py` | 9     | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 4   | `flowanalyzer/export/ops/onnx_export.py`               | 30    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 5   | `flowanalyzer/datasets/ops/preprocessing.py`           | 25    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 6   | `flowanalyzer/datasets/ops/normalization.py`           | 11    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 7   | `tests/unit/datasets/ops/test_generation.py`           | 20    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 8   | `tests/unit/fingerprint/ops/test_normalization.py`     | 6     | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 9   | `tests/unit/fingerprint/helper_classes.py`             | 12    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 10  | `tests/unit/versioning/test_utils.py`                  | 23    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 11  | `flowanalyzer/fingerprint/assets_inference.py`         | 11    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 12  | `flowanalyzer/fingerprint/assets_fitting.py`           | 27    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 13  | `flowanalyzer/export/assets_preparation.py`            | 13-14 | `from flowanalyzer.fingerprint.ops.normalization import (BscanNormalizationParams, ...)` |
| 14  | `tests/unit/fingerprint/test_assets_fitting.py`        | 18    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |
| 15  | `tests/unit/fingerprint/test_assets_inference.py`      | 18    | `from flowanalyzer.fingerprint.ops.normalization import BscanNormalizationParams`        |

**Note:** Files #11-15 are being deleted in Phases 1 and 6. Effective changes: 10 files.

### 5c. Imports of `fingerprint.ops.sampling` (-> `fingerprint.core.sampling`)

| #   | File                                                   | Line | Current Import                                                              |
| --- | ------------------------------------------------------ | ---- | --------------------------------------------------------------------------- |
| 1   | `flowanalyzer/fingerprint/ops/inference.py`            | 19   | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |
| 2   | `flowanalyzer/fingerprint/ops/normalizationbatched.py` | 10   | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |
| 3   | `flowanalyzer/export/ops/onnx_export.py`               | 31   | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |
| 4   | `flowanalyzer/datasets/ops/preprocessing.py`           | 26   | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |
| 5   | `flowanalyzer/fingerprint/assets_inference.py`         | 12   | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |
| 6   | `flowanalyzer/export/assets_preparation.py`            | 16   | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |
| 7   | `tests/unit/fingerprint/ops/test_sampling.py`          | 7    | `from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data` |

**Note:** Files #5 and #6 are being deleted. Effective changes: 5 files.

### 5d. Imports of `fingerprint.ops.normalizationbatched` (-> `fingerprint.core.normalizationbatched`)

| #   | File                                         | Line | Current Import                                                                               |
| --- | -------------------------------------------- | ---- | -------------------------------------------------------------------------------------------- |
| 1   | `flowanalyzer/fingerprint/ops/fitting.py`    | 25   | `from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches` |
| 2   | `flowanalyzer/datasets/ops/normalization.py` | 12   | `from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches` |
| 3   | `flowanalyzer/fingerprint/assets_fitting.py` | 28   | `from flowanalyzer.fingerprint.ops.normalizationbatched import fit_normalization_in_batches` |

**Note:** File #3 is being deleted. Effective changes: 2 files.

### 5e. Imports of `export.ops.pytorchexport` (-> `export.core.pytorchexport`)

| #   | File                                     | Line | Current Import                                                            |
| --- | ---------------------------------------- | ---- | ------------------------------------------------------------------------- |
| 1   | `flowanalyzer/export/ops/onnx_export.py` | 26   | `from flowanalyzer.export.ops.pytorchexport import PytorchToOnnxExporter` |
| 2   | `flowanalyzer/export/assets_encoder.py`  | 13   | `from flowanalyzer.export.ops.pytorchexport import PytorchToOnnxExporter` |
| 3   | `flowanalyzer/export/assets_decoder.py`  | 11   | `from flowanalyzer.export.ops.pytorchexport import PytorchToOnnxExporter` |

**Note:** Files #2 and #3 are being deleted. Effective changes: 1 file.

### Summary of Effective Import Updates (Excluding Deleted Files)

| File                                                   | Lines to Change | Modules Affected                                 |
| ------------------------------------------------------ | --------------- | ------------------------------------------------ |
| `flowanalyzer/fingerprint/ops/fitting.py`              | 24, 25          | normalization, normalizationbatched              |
| `flowanalyzer/fingerprint/ops/inference.py`            | 17, 18, 19      | cleaning, normalization, sampling                |
| `flowanalyzer/fingerprint/ops/normalizationbatched.py` | 8, 9, 10        | cleaning, normalization, sampling                |
| `flowanalyzer/export/ops/onnx_export.py`               | 26, 29, 30, 31  | pytorchexport, cleaning, normalization, sampling |
| `flowanalyzer/datasets/ops/preprocessing.py`           | 24, 25, 26      | cleaning, normalization, sampling                |
| `flowanalyzer/datasets/ops/normalization.py`           | 11, 12          | normalization, normalizationbatched              |
| `tests/unit/datasets/ops/test_generation.py`           | 20              | normalization                                    |
| `tests/unit/fingerprint/ops/test_cleaning.py`          | 7               | cleaning                                         |
| `tests/unit/fingerprint/ops/test_normalization.py`     | 6               | normalization                                    |
| `tests/unit/fingerprint/ops/test_sampling.py`          | 7               | sampling                                         |
| `tests/unit/fingerprint/helper_classes.py`             | 12              | normalization                                    |
| `tests/unit/versioning/test_utils.py`                  | 23              | normalization                                    |

**Total:** 12 files, 25 import lines to update

______________________________________________________________________

## 6. Test File Restructuring

### 6a. Asset Test Files to Delete

| #   | File Path                                         | Lines | Reason                                                                                                             |
| --- | ------------------------------------------------- | ----- | ------------------------------------------------------------------------------------------------------------------ |
| 1   | `tests/unit/fingerprint/test_assets_fitting.py`   | 244   | Tests asset functions in `assets_fitting.py` which is being deleted. The ops equivalents are tested via ops tests. |
| 2   | `tests/unit/fingerprint/test_assets_inference.py` | 201   | Tests asset function `fp_fingerprints` in `assets_inference.py` which is being deleted.                            |

**Migration note for `test_assets_inference.py`:** There is currently **no ops test** for `compute_fingerprints_op` (the ops equivalent of `fp_fingerprints`). The test logic should be migrated to a new `tests/unit/fingerprint/ops/test_inference.py` file before deleting the asset test. Key test patterns to preserve:

- Batch processing flow (loading -> cleaning -> sampling -> normalization -> embedding -> save)
- Mock setup for `load_bscans_from_file_list`, `clean_emat_sensor_data`, `sample_emat_sensor_data`
- Verification of call counts per batch

### 6b. Core Test Files to Move

These tests test pure core logic (no Dagster) and should move to mirror the `core/` directory:

| #   | Current Path                                       | New Path                                            | Tests                      |
| --- | -------------------------------------------------- | --------------------------------------------------- | -------------------------- |
| 1   | `tests/unit/fingerprint/ops/test_cleaning.py`      | `tests/unit/fingerprint/core/test_cleaning.py`      | `clean_emat_sensor_data`   |
| 2   | `tests/unit/fingerprint/ops/test_normalization.py` | `tests/unit/fingerprint/core/test_normalization.py` | `BscanNormalizationParams` |
| 3   | `tests/unit/fingerprint/ops/test_sampling.py`      | `tests/unit/fingerprint/core/test_sampling.py`      | `sample_emat_sensor_data`  |

**Create:** `tests/unit/fingerprint/core/__init__.py` (empty file)

**Note:** No export core tests to move — `tests/unit/export/ops/test_onnx_export.py` tests the Dagster ops (stays in `ops/`), and there are no existing tests for `pytorchexport.py`.

### 6c. Test Files That Stay in ops/ (Test Dagster Ops)

| #   | File Path                                      | Notes                                                                                                        |
| --- | ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 1   | `tests/unit/fingerprint/ops/test_model_ops.py` | Tests `load_fingerprint_model_op`, `log_fingerprint_model_op` — needs `_ops` string updates (see Section 3h) |
| 2   | `tests/unit/export/ops/test_onnx_export.py`    | Tests ONNX export ops — stays as-is                                                                          |

### 6d. Helper Files That Stay

| #   | File Path                                  | Notes                                                                                |
| --- | ------------------------------------------ | ------------------------------------------------------------------------------------ |
| 1   | `tests/unit/fingerprint/helper_classes.py` | `DummyModel`, `MockBscan` — shared test helpers, needs import update (see Section 5) |

______________________________________________________________________

## Execution Order

The recommended order within this cluster:

1. **Delete asset files** (Section 1) — removes 6 files
1. **Clean up definitions.py** (Section 2) — remove imports, asset jobs, list entries
1. **Remove `_ops` suffixes** (Section 3) — across 8 source files + 1 test file
1. **Create `core/` directories and move files** (Section 4) — 6 files move
1. **Update imports** (Section 5) — 12 files, 25 import lines
1. **Restructure tests** (Section 6) — move 3 test files, create 1 new test, delete 2 asset tests
1. **Run tests** — `poe test`
1. **Run pre-commit** — `uv run pre-commit run --all-files`

______________________________________________________________________

## Downstream Dependencies (No Changes Needed)

These files reference `Jobnames.fingerprint_inference` (non-ops) for directory paths and will **not** need any changes since the ops jobs are taking over the same name values:

- `flowanalyzer/autocalibration/assets.py` (will be deleted in Cluster 3)
- `flowanalyzer/automation/autocalibration.py`
- `flowanalyzer/resources.py`
- `tests/unit/configs/test_job_config.py`

______________________________________________________________________

## Risk Notes

- **Storage path compatibility:** `Jobnames.fingerprint_inference` already equals `"01_job_fingerprint_inference"`. After removing `_ops`, the ops job will use this same value, so all existing storage paths remain valid.
- **Sensor compatibility:** The sensors will reference `Jobnames.fingerprint_inference` (resolving to the same string) and will correctly trigger the renamed ops job.
- **`InconsistentConfigurationError` duplication:** The class exists in both `assets_fitting.py` (deleted) and `ops/fitting.py` (kept). No code is lost.
- **Missing ops test for inference:** `compute_fingerprints_op` has no dedicated test. The logic from `test_assets_inference.py` should be migrated before deletion.
