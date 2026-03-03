# Phase 17: Flow Feature Inference Job (NEW)

**Job**: `job_feature_inference` → `job_flowfeature_inference_ops`\
**Job Name Constant**: `Jobnames.flowfeature_inference` (`62_job_flowfeature_inference`)\
**Sensor Triggered**: **YES** (`flowfeature_inference_sensor`)\
**Complexity**: High (5 assets + sensor + dynamic partitions)\
**Partitioned**: Yes (`flowfeature_sensor_partitions`)

______________________________________________________________________

## Overview

This is a **NEW phase** introduced by the main merge. The flow feature inference job
applies a trained `FlowFeatureModel` to generate flow features from new datahandler
outputs. It is **sensor-triggered** with dynamic partitioning for different flow regimes.

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/flowregime/`:

### From `assets.py`

| #   | Asset Name                 | Description                      | Partitioned |
| --- | -------------------------- | -------------------------------- | ----------- |
| 1   | `fr_datahandler_files`     | Collect datahandler output files | Yes         |
| 2   | `fr_direct_signals_loaded` | Extract direct signal magnitudes | Yes         |

### From `assets_inference.py`

| #   | Asset Name        | Description                       | Partitioned |
| --- | ----------------- | --------------------------------- | ----------- |
| 3   | `fr_loaded_model` | Load FlowFeatureModel from MLflow | Yes         |
| 4   | `fr_flowfeature`  | Generate flow features            | Yes         |

### From `automation/sensors.py`

| Component                      | Description                                               |
| ------------------------------ | --------------------------------------------------------- |
| `flowfeature_inference_sensor` | Monitors for new datahandler files and triggers inference |

______________________________________________________________________

## Dynamic Partitions

**Definition**: `flowfeature_sensor_partitions` (from `automation/flowregime.py`)

```python
flowfeature_sensor_partitions = DynamicPartitionsDefinition(name="flowfeature")
```

**Partition Keys** (added dynamically by sensor):

| Partition Key     | Period Min | Period Max | Window   |
| ----------------- | ---------- | ---------- | -------- |
| `slug_regime`     | 1s         | 60s        | 1 hour   |
| `slowslug_regime` | 60s        | 1 hour     | 12 hours |
| `trend_regime`    | 1 hour     | 48 hours   | 7 days   |

______________________________________________________________________

## Sensor Details

**File**: `flowanalyzer/automation/sensors.py`

```python
@sensor(
    name="flowfeature_inference_sensor",
    job_name=Jobnames.flowfeature_inference,
    minimum_interval_seconds=180,
    required_resource_keys={"emat_input_storage", "output_storage", "configuration_storage"},
)
def flowfeature_inference_sensor(context: SensorEvaluationContext):
    """
    Sensor checks input_storage for files between start time and current time.
    If new files are found, triggers flowfeature inference job for partition.
    """
```

**Sensor Logic** (from `automation/flowregime.py`):

1. Load job configurations from `configuration_storage`
1. Check for active job runs (max concurrent = number of configs)
1. For each configuration:
   - Get input file timestamps from `datahandler_input_storage`
   - For each partition (slug_regime, slowslug_regime, trend_regime):
     - Find oldest unprocessed time window
     - Create run request with partition-specific config
1. Return list of run requests

**Partition-Specific Config**:

| Partition         | Feature Keys                        |
| ----------------- | ----------------------------------- |
| `slug_regime`     | `liquid_coverage`, `flow_stability` |
| `slowslug_regime` | `flow_stability`                    |
| `trend_regime`    | `flow_stability`                    |

______________________________________________________________________

## Asset Details

### `fr_loaded_model`

```python
@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_loaded_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> FlowFeatureModel | None:
    """Load FlowFeatureModel from MLflow."""
```

**Config**: `ModelConfig`

```python
class ModelConfig(Config):
    run_id: str = ""
    registered_model_name: str = "fr-flowfeature"
    version: int = 0
    alias: str = ""
```

### `fr_flowfeature`

```python
@asset(
    required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"},
    group_name="flowfeature",
    partitions_def=flowfeature_sensor_partitions,
)
def fr_flowfeature(
    context: AssetExecutionContext,
    fr_datahandler_files: list[EmatSensorDataFile],
    fr_direct_signals_loaded: tuple[np.ndarray, np.ndarray] | None,
    fr_loaded_model: FlowFeatureModel | None,
    config: FlowFeatureConfig,
):
    """Generate flow features from EMAT sensor data."""
```

**Config**: `FlowFeatureConfig`

```python
class FlowFeatureConfig(Config):
    period_of_interest_min: float = 1
    period_of_interest_max: float = 60
    min_cycle_count: float = 3
    window: float = 60 * 60
    feature_keys: list[str] = ["liquid_coverage", "flow_stability", ...]
    data_tag: str = "default"
    log_feature_plots: bool = True
```

**Output**:

- Saves features to parquet files per feature key
- Optionally logs feature plots to MLflow
- Updates processed timestamps for sensor tracking

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/flowregime/ops/inference.py`

**Jobs**: `flowanalyzer/flowregime/jobs.py` (add inference job)

### Shared Ops (from Phase 14/16)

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

Same as Phase 16 - see Phase 16 documentation.

### New Ops

#### `load_flowfeature_model_op`

**Location**: `flowanalyzer/flowregime/ops/inference.py`

```python
@op(required_resource_keys={"mlflow_resource", "set_configuration"})
def load_flowfeature_model_op(
    context: OpExecutionContext,
    config: ModelConfig,
) -> FlowFeatureModel | None:
    """Load FlowFeatureModel from MLflow.

    Args:
        context: Dagster op execution context.
        config: Model configuration with run_id, version, or alias.

    Returns:
        Loaded FlowFeatureModel or None if set_configuration is True.
    """
    if context.resources.set_configuration:
        return None

    flowfeaturemodel = get_model_from_class(
        model_name=config.registered_model_name,
        run_id=config.run_id,
        version=config.version,
        alias=config.alias,
    )

    if flowfeaturemodel is None:
        context.log.error(f"No model found for {config.registered_model_name}")

    return flowfeaturemodel
```

#### `predict_flowfeatures_op`

**Location**: `flowanalyzer/flowregime/ops/inference.py`

```python
@op(required_resource_keys={"output_storage", "mlflow_resource", "set_configuration"})
def predict_flowfeatures_op(
    context: OpExecutionContext,
    datahandler_files: list[EmatSensorDataFile],
    direct_signals: tuple[np.ndarray, np.ndarray] | None,
    model: FlowFeatureModel | None,
    config: FlowFeatureConfig,
) -> None:
    """Generate flow features using trained model.

    Args:
        context: Dagster op execution context.
        datahandler_files: List of input datahandler files.
        direct_signals: Tuple of (ds_times, ds_amplitudes) arrays.
        model: Loaded FlowFeatureModel.
        config: Flow feature configuration.
    """
    if context.resources.set_configuration:
        return

    ds_times, ds_amplitudes = direct_signals

    flow_features = model.predict(
        ds_times=ds_times,
        ds_amplitudes=ds_amplitudes,
        period_of_interest_min=config.period_of_interest_min,
        period_of_interest_max=config.period_of_interest_max,
        min_cycle_count=config.min_cycle_count,
        window=config.window,
    )

    for key in model.feature_calculators.keys():
        save_features_to_parquet(
            data_storage=context.resources.output_storage,
            features=flow_features[key],
            feature_key=key,
            filedir=[key, config.data_tag],
            logger=context.log,
            job_name=context.job_name,
        )

        if config.log_feature_plots:
            log_features_plot(
                features=flow_features[key],
                feature_key=key,
                ylabel=f"{key.capitalize()} [a.u.]",
            )

    update_processed_timestamps(
        files=datahandler_files,
        logger=context.log,
        job_name=context.job_name,
        output_storage=context.resources.output_storage,
        data_tag=config.data_tag,
    )

    context.log.info("Finished processing flow features.")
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
from flowanalyzer.flowregime.ops.inference import (
    load_flowfeature_model_op,
    predict_flowfeatures_op,
)
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.flowfeature_inference_ops,
    description="Job to generate flow features using trained FlowFeatureModel.",
)
def job_flowfeature_inference_ops():
    """Generate flow features from datahandler outputs using trained model."""
    datahandler_files = collect_datahandler_files_op()
    direct_signals = extract_direct_signal_magnitudes_op(
        datahandler_files=datahandler_files,
    )
    model = load_flowfeature_model_op()
    predict_flowfeatures_op(
        datahandler_files=datahandler_files,
        direct_signals=direct_signals,
        model=model,
    )
```

______________________________________________________________________

## Pipeline Flow

```
collect_datahandler_files_op ──────────┐
         │                              │
         ▼                              │
extract_direct_signal_magnitudes_op    │
         │                              │
         │                              │
load_flowfeature_model_op              │
         │                              │
         ├──────────────────────────────┤
         │                              │
         ▼                              ▼
      predict_flowfeatures_op
         │
         ├── Save features to parquet
         ├── Log feature plots (optional)
         └── Update processed timestamps
```

______________________________________________________________________

## Sensor Migration

### Current Sensor

The sensor triggers the asset-based job:

```python
@sensor(
    name="flowfeature_inference_sensor",
    job_name=Jobnames.flowfeature_inference,  # Asset job
    ...
)
```

### Updated Sensor

Update to trigger the op-based job:

```python
@sensor(
    name="flowfeature_inference_sensor",
    job_name=Jobnames.flowfeature_inference_ops,  # Op job
    ...
)
```

### Sensor Function

The `flowfeature_job_sensor` function in `automation/flowregime.py` needs to be updated
to use op-based config structure:

```python
def flowfeature_job_sensor(...) -> list[RunRequest]:
    # Update config keys from asset names to op names
    # OLD: job_config["ops"]["fr_datahandler_files"]["config"]
    # NEW: job_config["ops"]["collect_datahandler_files_op"]["config"]
    
    # OLD: job_config["ops"]["fr_flowfeature"]["config"]
    # NEW: job_config["ops"]["predict_flowfeatures_op"]["config"]
```

______________________________________________________________________

## Configuration

### Config Classes

**`ModelConfig`** (from `flowanalyzer/flowregime/configs.py`):

```python
class ModelConfig(Config):
    run_id: str = ""
    registered_model_name: str = "fr-flowfeature"
    version: int = 0
    alias: str = ""
```

**`FlowFeatureConfig`** (from `flowanalyzer/flowregime/configs.py`):

```python
class FlowFeatureConfig(Config):
    period_of_interest_min: float = 1
    period_of_interest_max: float = 60
    min_cycle_count: float = 3
    window: float = 60 * 60
    feature_keys: list[str] = [...]
    data_tag: str = "default"
    log_feature_plots: bool = True
```

### Example Config YAML

**File**: `configs/jobs/flowregime/62_job_flowfeature_inference.yaml`

```yaml
ops:
  collect_datahandler_files_op:
    config:
      start_time: "2024-01-01 00:00:00"
      stop_time: "2024-01-02 00:00:00"
      filter_string: ""
      file_extension: ".hdf5"
  
  load_flowfeature_model_op:
    config:
      registered_model_name: "fr-flowfeature"
      run_id: ""
      version: 0
      alias: "production"
  
  predict_flowfeatures_op:
    config:
      period_of_interest_min: 1
      period_of_interest_max: 60
      min_cycle_count: 3
      window: 3600
      feature_keys:
        - liquid_coverage
        - flow_stability
      data_tag: "slug_regime"
      log_feature_plots: false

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
      experiment_name: "flowfeature_inference"
```

______________________________________________________________________

## Implementation Checklist

- [x] Create `flowanalyzer/flowregime/ops/inference.py`
- [x] Implement `load_flowfeature_model_op`
- [x] Implement `predict_flowfeatures_op`
- [x] Verify shared ops exist in `flowanalyzer/flowregime/ops/estimation.py`
- [x] Add `job_flowfeature_inference_ops` to `flowanalyzer/flowregime/jobs.py`
- [x] Add `flowfeature_inference_ops` to `Jobnames` class
- [x] Add job to `get_job_list()` in `definitions.py`
- [x] Update `flowfeature_inference_sensor` to use op job:
  - [x] Update job_name to `Jobnames.flowfeature_inference_ops`
  - [x] Update config key mappings in `flowfeature_job_sensor`
- [x] Create config YAML files for each partition
- [x] Write unit tests in `tests/unit/flowregime/ops/test_inference.py`:
  - [x] Test `load_flowfeature_model_op`
  - [x] Test `predict_flowfeatures_op`
- [ ] **Write concurrency test** (multiple partitions simultaneously) - Deferred to integration testing phase
- [ ] Run `uv run pre-commit run --all-files` - Optional before commit
- [ ] Test sensor triggering in Dagster UI - Requires deployment
- [ ] Commit: `feat(flowregime): add flow feature inference op job with sensor`

______________________________________________________________________

## Concurrency Considerations

Since this job is sensor-triggered with 3 partitions, multiple runs may execute
concurrently. Ensure:

1. **Resource isolation**: Each partition writes to separate directories (`data_tag`)
1. **File locking**: No conflicts when updating processed timestamps
1. **MLflow isolation**: Use separate experiment names or run tags per partition
1. **Output storage**: Partition-aware output paths prevent overwrites

______________________________________________________________________

## Notes

- This job is **sensor-triggered** - the sensor monitors for new datahandler files
- Dynamic partitions allow different flow regime analyses on the same data
- The `data_tag` config controls output directory structure
- Feature plots are disabled during sensor runs (`log_feature_plots: false`)
- Processed timestamps are tracked per `data_tag` to avoid reprocessing
- Phase 16 (fitting) must be completed first to have trained models available
