# Phase 16: Flow Feature Fitting Job (NEW)

**Job**: `job_feature_fitting` → `job_flowfeature_fitting_ops`\
**Job Name Constant**: `Jobnames.flowfeature_fitting` (`61_job_flowfeature_fitting`)\
**Sensor Triggered**: No\
**Complexity**: Medium (3 assets)\
**Partitioned**: Yes (`flowfeature_sensor_partitions`)

______________________________________________________________________

## Overview

This is a **NEW phase** introduced by the main merge. The flow feature fitting job
trains a `FlowFeatureModel` on direct signal data extracted from datahandler outputs.

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/flowregime/`:

### From `assets.py`

| #   | Asset Name                 | Description                      | Partitioned |
| --- | -------------------------- | -------------------------------- | ----------- |
| 1   | `fr_datahandler_files`     | Collect datahandler output files | Yes         |
| 2   | `fr_direct_signals_loaded` | Extract direct signal magnitudes | Yes         |

### From `assets_fitting.py`

| #   | Asset Name | Description                            | Partitioned |
| --- | ---------- | -------------------------------------- | ----------- |
| 3   | `fr_model` | Fit and log FlowFeatureModel to MLflow | Yes         |

______________________________________________________________________

## Asset Details

### `fr_datahandler_files`

```python
@asset(
    required_resource_keys={"datahandler_input_storage", "output_storage", "set_configuration"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_datahandler_files(
    context: AssetExecutionContext,
    config: EmatSensorFilesConfig,
):
    """Collect datahandler output files."""
```

**Resources**: `datahandler_input_storage`, `output_storage`, `set_configuration`\
**Config**: `EmatSensorFilesConfig` (start_time, stop_time, filter_string, file_extension)\
**Output**: `list[EmatSensorDataFile]`

### `fr_direct_signals_loaded`

```python
@asset(
    group_name="flowfeature",
    required_resource_keys={"set_configuration"},
    partitions_def=flowfeature_sensor_partitions,
)
def fr_direct_signals_loaded(
    context: AssetExecutionContext,
    fr_datahandler_files: list[EmatSensorDataFile],
):
    """Extract direct signal magnitudes."""
```

**Input**: `fr_datahandler_files`\
**Output**: `tuple[np.ndarray, np.ndarray]` (ds_times, ds_amplitudes)

### `fr_model`

```python
@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_model(
    context: AssetExecutionContext,
    fr_direct_signals_loaded: tuple[np.ndarray, np.ndarray],
):
    """Fit and log FlowFeatureModel to MLflow."""
```

**Input**: `fr_direct_signals_loaded`\
**Resources**: `output_storage`, `mlflow_resource`\
**Logic**:

1. Get model from class (`fr-flowfeature`)
1. Fit model with `ds_times` and `ds_amplitudes`
1. Log model to MLflow
1. Set model name tag
1. Log Dagster run config

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/flowregime/ops/fitting.py`

**Jobs**: `flowanalyzer/flowregime/jobs.py` (add fitting job)

### Shared Ops (from Phase 14)

Import from `flowanalyzer/flowregime/ops/estimation.py`:

```python
from flowanalyzer.flowregime.ops.estimation import (
    collect_datahandler_files_op,
    extract_direct_signal_magnitudes_op,
)
```

______________________________________________________________________

## Op Definitions

### Shared Ops (from Phase 14)

#### `collect_datahandler_files_op`

- **Input**: `EmatSensorFilesConfig`
- **Output**: `list[EmatSensorDataFile]`
- **Resources**: `datahandler_input_storage`, `output_storage`, `set_configuration`

#### `extract_direct_signal_magnitudes_op`

- **Input**: `list[EmatSensorDataFile]`
- **Output**: `tuple[np.ndarray, np.ndarray]`
- **Resources**: `set_configuration`

### New Op

#### `fit_flowfeature_model_op`

**Location**: `flowanalyzer/flowregime/ops/fitting.py`

```python
@op(required_resource_keys={"output_storage", "mlflow_resource"})
def fit_flowfeature_model_op(
    context: OpExecutionContext,
    direct_signals: tuple[np.ndarray, np.ndarray],
) -> None:
    """Fit and log FlowFeatureModel to MLflow.

    Args:
        context: Dagster op execution context.
        direct_signals: Tuple of (ds_times, ds_amplitudes) arrays.
    """
    ds_times, ds_amplitudes = direct_signals

    flowfeaturemodel = get_model_from_class(
        model_name="fr-flowfeature",
    )

    flowfeaturemodel.fit(ds_times=ds_times, ds_amplitudes=ds_amplitudes)

    mlflow_run_id = get_mlflow_run_id_from_context(context=context)

    run_config = get_run_config(context)
    log_abstract_model(
        model=flowfeaturemodel,
        run_id=mlflow_run_id,
        tags=get_tags(context=context, run_config=run_config),
    )

    set_model_name_tag(
        job_name=context.job_name,
        model=flowfeaturemodel,
        job_config=run_config,
        logger=context.log,
    )
    log_dagster_run_config(config=run_config)
```

______________________________________________________________________

## Job Definition

**File**: `flowanalyzer/flowregime/jobs.py`

```python
from dagster import job

from flowanalyzer.flowregime.ops.estimation import (
    collect_datahandler_files_op,
    extract_direct_signal_magnitudes_op,
)
from flowanalyzer.flowregime.ops.fitting import fit_flowfeature_model_op
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.flowfeature_fitting_ops,  # Need to add to Jobnames class
    description="Job to fit FlowFeatureModel on datahandler direct signal data.",
)
def job_flowfeature_fitting_ops():
    """Fit FlowFeatureModel on direct signal data from datahandler outputs."""
    datahandler_files = collect_datahandler_files_op()
    direct_signals = extract_direct_signal_magnitudes_op(
        datahandler_files=datahandler_files,
    )
    fit_flowfeature_model_op(direct_signals=direct_signals)
```

______________________________________________________________________

## Pipeline Flow

```
collect_datahandler_files_op
         │
         ▼
extract_direct_signal_magnitudes_op
         │
         ▼
  fit_flowfeature_model_op
         │
         ▼
    [Model logged to MLflow]
```

______________________________________________________________________

## Configuration

### Config Classes

**`EmatSensorFilesConfig`** (from `flowanalyzer/data/configs.py`):

```python
class EmatSensorFilesConfig(Config):
    start_time: str = ""
    stop_time: str = ""
    filter_string: str = ""
    file_extension: str = ".hdf5"
```

### Example Config YAML

**File**: `configs/jobs/flowregime/61_job_flowfeature_fitting.yaml`

```yaml
ops:
  collect_datahandler_files_op:
    config:
      start_time: "2024-01-01 00:00:00"
      stop_time: "2024-01-02 00:00:00"
      filter_string: ""
      file_extension: ".hdf5"

resources:
  datahandler_input_storage:
    config:
      base_path: "/path/to/datahandler/outputs"
      sensor_id: "sensor_001"
      experiment_id: "exp_001"
  output_storage:
    config:
      base_path: "/path/to/output"
  mlflow_resource:
    config:
      tracking_uri: "http://localhost:5000"
      experiment_name: "flowfeature_fitting"
```

______________________________________________________________________

## Jobnames Update

**File**: `flowanalyzer/utils/filenames.py`

Add new job name constant:

```python
class Jobnames:
    # ... existing names ...
    flowfeature_fitting: str = "61_job_flowfeature_fitting"
    flowfeature_fitting_ops: str = "61_job_flowfeature_fitting_ops"  # NEW
    flowfeature_inference: str = "62_job_flowfeature_inference"
    flowfeature_inference_ops: str = "62_job_flowfeature_inference_ops"  # NEW (Phase 17)
```

______________________________________________________________________

## Implementation Checklist

- [x] Create `flowanalyzer/flowregime/ops/fitting.py`
- [x] Implement `fit_flowfeature_model_op`
- [x] Verify shared ops exist in `flowanalyzer/flowregime/ops/estimation.py`
- [x] Add `job_flowfeature_fitting_ops` to `flowanalyzer/flowregime/jobs.py`
- [x] Add `flowfeature_fitting_ops` to `Jobnames` class
- [x] Add job to `get_job_list()` in `definitions.py`
- [ ] Create config YAML file (existing file used)
- [x] Write unit tests in `tests/unit/flowregime/ops/test_fitting.py`:
  - [x] Test `fit_flowfeature_model_op`
- [ ] Write integration test (skipped - focus on unit tests per instructions)
- [x] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [x] Commit: `feat(flowregime): add job_flowfeature_fitting_ops (Phase 16)`

**Status**: ✅ **COMPLETED** (2026-03-03)

______________________________________________________________________

## Notes

- This job is **NOT sensor-triggered** - it's run manually to train models
- The fitted model is used by Phase 17 (inference) via MLflow model registry
- Model name tag format: `fr-flowfeature` (matches `get_model_from_class` call)
- Partitioning allows fitting different models for different flow regimes
- Phase 14 ops are shared - ensure they're implemented before Phase 16
