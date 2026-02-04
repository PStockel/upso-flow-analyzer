# Phase 1: Dataset Generation Job

**Job**: `job_generate_dataset` → `job_generate_dataset_ops`  
**Sensor Triggered**: No  
**Complexity**: Medium (4 assets)

---

## Current Assets

Located in `flowanalyzer/datasets/assets.py`:

1. `get_sensor_files` (multi-asset) - Returns sensor files list + config
2. `dataset_normalization_parameters` - Computes normalization params from sensor files
3. `dataset_preprocessed` - Preprocesses and saves dataset
4. `dataset_test_references` - Loads reference data for test datasets (conditional)

**Dependencies**: `flowanalyzer/data/assets.py` for `get_sensor_files`

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/datasets/ops/job_ops.py`
```python
@op
def collect_sensor_files_op(...)
    
@op
def compute_normalization_parameters_op(...)
    
@op
def preprocess_dataset_op(...)
    
@op
def load_test_references_op(...)
    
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

---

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

---

## Job Definition

Add to `flowanalyzer/definitions.py`:

```python
from flowanalyzer.datasets.ops.job_ops import job_generate_dataset_ops

def get_job_list():
    return [
        job_generate_dataset,  # Keep existing
        job_generate_dataset_ops,  # Add new
        ...
    ]
```

---

## Testing

### Unit Tests: `tests/unit/datasets/ops/test_job_ops.py`

```python
def test_collect_sensor_files_op()
def test_compute_normalization_parameters_op()
def test_preprocess_dataset_op()
def test_load_test_references_op()
```

### Integration Test

```python
def test_job_generate_dataset_ops_full_execution()
```

---

## Implementation Checklist

- [ ] Create `flowanalyzer/datasets/ops/job_ops.py`
- [ ] Implement `collect_sensor_files_op`
- [ ] Implement `compute_normalization_parameters_op`
- [ ] Implement `preprocess_dataset_op`
- [ ] Implement `load_test_references_op`
- [ ] Define `job_generate_dataset_ops`
- [ ] Update `DatasetGenerationOpConfig` in `configs.py`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests
- [ ] Write integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(datasets): migrate dataset generation to op job`

---

## Notes

- This is the foundational job - sets pattern for all others
- No sensor update needed (not sensor-triggered)
- `collect_sensor_files_op` logic will be reused in many phases
- Consider extracting shared ops to `flowanalyzer/shared/ops/` if used >3 times
