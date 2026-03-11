# Cluster 6: Ops-only Phases (1, 10)

**Phases:** Dataset Generation (1), Pretrained Backbone (10)

**Status:** Not started

**Note:** These phases never had asset counterparts -- only ops versions exist. This is the simplest cluster: suffix removal only.

______________________________________________________________________

## Table of Contents

1. [Verification: No Asset Cleanup Needed](#1-verification-no-asset-cleanup-needed)
1. [\_ops Suffix Removal](#2-_ops-suffix-removal)

______________________________________________________________________

## 1. Verification: No Asset Cleanup Needed

- No asset files exist for dataset generation or pretrained backbone
- No asset job definitions in definitions.py for these phases
- No asset list entries in `get_assets_list()`
- No ops/core separation needed -- files are properly organized
- No file movements required

______________________________________________________________________

## 2. \_ops Suffix Removal

### 2a. flowanalyzer/utils/filenames.py -- Delete \_ops Constants

| Line | Current                                                                             | Action          |
| ---- | ----------------------------------------------------------------------------------- | --------------- |
| 111  | `dataset_generation_ops: str = "50_job_dataset_generation_ops"`                     | **DELETE line** |
| 114  | `register_pretrained_backbone_ops: str = "52_job_register_pretrained_backbone_ops"` | **DELETE line** |

**Keep:** Non-ops constants on lines 110, 113.

### 2b. flowanalyzer/datasets/jobs.py -- Rename Job Function + Decorator

| Line | Current                                 | Change To                           |
| ---- | --------------------------------------- | ----------------------------------- |
| 17   | `name=Jobnames.dataset_generation_ops,` | `name=Jobnames.dataset_generation,` |
| 20   | `def job_generate_dataset_ops():`       | `def job_generate_dataset():`       |

### 2c. flowanalyzer/backbone/jobs.py -- Rename Job Function + Decorator

| Line | Current                                           | Change To                                     |
| ---- | ------------------------------------------------- | --------------------------------------------- |
| 41   | `name=Jobnames.register_pretrained_backbone_ops,` | `name=Jobnames.register_pretrained_backbone,` |
| 44   | `def job_register_pretrained_backbone_ops():`     | `def job_register_pretrained_backbone():`     |

### 2d. flowanalyzer/definitions.py -- Import + Reference Updates

| Line | Current                                                           | Change To                                                     |
| ---- | ----------------------------------------------------------------- | ------------------------------------------------------------- |
| 56   | `job_register_pretrained_backbone_ops,`                           | `job_register_pretrained_backbone,`                           |
| 60   | `from flowanalyzer.datasets.jobs import job_generate_dataset_ops` | `from flowanalyzer.datasets.jobs import job_generate_dataset` |
| 301  | `job_generate_dataset_ops,`                                       | `job_generate_dataset,`                                       |
| 315  | `job_register_pretrained_backbone_ops,`                           | `job_register_pretrained_backbone,`                           |

### 2e. flowanalyzer/datasets/configs.py -- Update Docstring

| Line | Current                                                                      | Change To                                                                |
| ---- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| 76   | `Note: This config class is currently not used by job_generate_dataset_ops.` | `Note: This config class is currently not used by job_generate_dataset.` |

### 2f. tests/unit/configs/test_job_config.py -- Update Test Parameters

| Line | Current                                                                                     | Change To                                                                               |
| ---- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| 22   | `(Jobnames.dataset_generation_ops, "configs/jobs/backbone/50_job_dataset_generation.yaml")` | `(Jobnames.dataset_generation, "configs/jobs/backbone/50_job_dataset_generation.yaml")` |
| 26   | `Jobnames.register_pretrained_backbone_ops,`                                                | `Jobnames.register_pretrained_backbone,`                                                |

______________________________________________________________________

## Execution Order

1. **Delete \_ops constants** from `filenames.py` (Section 2a)
1. **Rename job functions** in `datasets/jobs.py` and `backbone/jobs.py` (Sections 2b, 2c)
1. **Update imports and references** in `definitions.py` (Section 2d)
1. **Update docstring** in `datasets/configs.py` (Section 2e)
1. **Update test parameters** in `test_job_config.py` (Section 2f)
1. **Run tests** -- `poe test`
1. **Run pre-commit** -- `uv run pre-commit run --all-files`

______________________________________________________________________

## Total Changes

**9 exact locations** across 6 files:

| File                                    | Changes          |
| --------------------------------------- | ---------------- |
| `flowanalyzer/utils/filenames.py`       | 2 lines deleted  |
| `flowanalyzer/datasets/jobs.py`         | 2 lines modified |
| `flowanalyzer/backbone/jobs.py`         | 2 lines modified |
| `flowanalyzer/definitions.py`           | 4 lines modified |
| `flowanalyzer/datasets/configs.py`      | 1 line modified  |
| `tests/unit/configs/test_job_config.py` | 2 lines modified |
