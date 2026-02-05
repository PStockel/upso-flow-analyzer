# Phase 1: Dataset Generation Job

**Job**: `job_generate_dataset` → `job_generate_dataset_ops`\
**Sensor Triggered**: No\
**Complexity**: Medium (4 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/datasets/assets.py`:

1. `get_sensor_files` (multi-asset) - Returns sensor files list + config
1. `dataset_normalization_parameters` - Computes normalization params from sensor files
1. `dataset_preprocessed` - Preprocesses and saves dataset
1. `dataset_test_references` - Loads reference data for test datasets (conditional)

**Dependencies**: `flowanalyzer/data/assets.py` for `get_sensor_files`

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/datasets/ops/generation.py`

```python
@op
def compute_normalization_parameters_op(...)
    
@op
def preprocess_dataset_op(...)
    
@op
def load_test_references_op(...)
```

**Shared Ops**: `flowanalyzer/data/ops/common_ops.py` (CREATED IN THIS PHASE)

```python
@op
def collect_sensor_files_op(...)
    # Will be reused in Phases 3, 4, 11, 12, 13, 15
```

**Jobs**: `flowanalyzer/datasets/jobs.py`

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
from flowanalyzer.datasets.ops.get_normalization_params import (
    compute_normalization_parameters_op,
)
from flowanalyzer.datasets.ops.reference import load_test_references_op
from flowanalyzer.datasets.ops.preprocessing import preprocess_dataset_op


@job
def job_generate_dataset_ops(...)
```

**Config**: Update `flowanalyzer/datasets/configs.py`

```python
class DatasetGenerationOpConfig(Config):
    sensor_files: EmatSensorFilesConfig
    batch: BatchDatasetConfig
    test_references: TestReferenceConfig
```

______________________________________________________________________

## Op Definitions

### `collect_sensor_files_op`

- **Input**: Config with time range, filter, extension
- **Output**: `list[EmatSensorDataFile]`
- **Logic**: Reuse `flowanalyzer.data.sensor.file.collect_sensor_files()`
- **Resources**: `emat_input_storage`

### `compute_normalization_parameters_op`

- **Input**: `list[EmatSensorDataFile]`
- **Output**: `BscanNormalizationParams`
- **Logic**: Reuse existing normalization fitting logic
- **Resources**: `dataset_pipeline_config`

### `preprocess_dataset_op`

- **Input**: Sensor files, normalization params, config
- **Output**: `DatasetMetadata`
- **Logic**: Reuse `preprocess_sensor_files()` from `datasets/ops/preprocessing.py`
- **Resources**: `dataset_storage`, `dataset_pipeline_config`

### `load_test_references_op`

- **Input**: `DatasetMetadata`, config
- **Output**: `dict[str, pd.DataFrame] | None`
- **Logic**: Reuse reference loading logic (conditional on test dataset)
- **Resources**: `reference_output_storage`, `dataset_storage`

______________________________________________________________________

## Job Definition

Add to `flowanalyzer/definitions.py`:

```python
from flowanalyzer.datasets.jobs import job_generate_dataset_ops


def get_job_list():
    return [
        job_generate_dataset,  # Keep existing
        job_generate_dataset_ops,  # Add new
        ...,
    ]
```

______________________________________________________________________

## Testing

### Unit Tests: `tests/unit/datasets/ops/test_generation.py`

```python
def test_compute_normalization_parameters_op()
def test_preprocess_dataset_op()
def test_load_test_references_op()
```

### Unit Tests: `tests/unit/data/ops/test_common_ops.py`

```python
def test_collect_sensor_files_op()
```

### Integration Test

```python
def test_job_generate_dataset_ops_full_execution()
```

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/data/ops/common_ops.py` (SHARED)
- [ ] Implement `collect_sensor_files_op` (reused in 6 other phases)
- [ ] Create `flowanalyzer/datasets/ops/generation.py`
- [ ] Implement `compute_normalization_parameters_op`
- [ ] Implement `preprocess_dataset_op`
- [ ] Implement `load_test_references_op`
- [ ] Create `flowanalyzer/datasets/jobs.py`
- [ ] Define `job_generate_dataset_ops` with imports from shared ops
- [ ] Update `DatasetGenerationOpConfig` in `configs.py`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests for `common_ops.py`
- [ ] Write unit tests for `generation.py`
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(datasets): migrate dataset generation to op job`

______________________________________________________________________

## Notes

- This is the foundational job - sets pattern for all others
- No sensor update needed (not sensor-triggered)
- **IMPORTANT**: Creates `flowanalyzer/data/ops/common_ops.py` with `collect_sensor_files_op`
- This shared op will be reused in Phases 3, 4, 11, 12, 13, 15 (6 phases)
- Following phases should IMPORT this op, not recreate it
