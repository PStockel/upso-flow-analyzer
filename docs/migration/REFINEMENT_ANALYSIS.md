# Migration Strategy Refinements

## Analysis

The SHARED_OPS_STRATEGY.md is **excellent** and should be kept. It identifies:

- 10 shared ops across 3 locations (15-20% duplication savings)
- Clear dependency graph
- Critical path for sensor-triggered jobs

### Key Insights from Strategy

1. **Phase 1** creates foundational `collect_sensor_files_op` (used in 7 phases)
1. **Phase 4** creates `load_sensor_configuration_op` (used in 3 sensor phases)
1. **Phase 6** creates AC inference ops (reused in Phase 7)
1. Phases must execute in order to avoid rework

______________________________________________________________________

## Refined Structure

### 1. Op File Naming

**Reject**: Generic `job_ops.py` files\
**Accept**: Descriptive names representing op purpose

**New naming conventions**:

| Phase | Workflow             | Op File(s)             | Purpose                              |
| ----- | -------------------- | ---------------------- | ------------------------------------ |
| 1     | datasets             | `ops/generation.py`    | Dataset generation ops               |
| 1     | data                 | `ops/common_ops.py`    | **SHARED** sensor file collection    |
| 2     | backbone             | `ops/training.py`      | Backbone training ops                |
| 3     | fingerprint          | `ops/fitting.py`       | Fingerprint fitting ops              |
| 4     | fingerprint          | `ops/inference.py`     | Fingerprint inference ops            |
| 4     | automation           | `ops/sensor_ops.py`    | **SHARED** sensor configuration      |
| 5     | autocalibration      | `ops/training.py`      | AC training ops                      |
| 6     | autocalibration      | `ops/inference.py`     | AC inference ops (reused in Phase 7) |
| 7     | autocalibration      | `ops/testing.py`       | AC testing/evaluation ops            |
| 8     | preprocess_reference | `ops/preprocessing.py` | Reference preprocessing ops          |
| 9     | preprocess_gaslift   | `ops/preprocessing.py` | Gaslift preprocessing ops            |
| 10    | model                | `ops/registration.py`  | Model registration ops               |
| 11    | emlichheim           | `ops/fitting.py`       | Emlichheim fitting ops               |
| 12    | emlichheim           | `ops/inference.py`     | Emlichheim inference ops             |
| 13    | features             | `ops/extraction.py`    | Feature extraction ops               |
| 14    | flowregime           | `ops/estimation.py`    | Flow regime estimation ops           |
| 15    | export               | `ops/onnx_export.py`   | ONNX export ops                      |

**Rationale**:

- Descriptive names: `training.py`, `inference.py`, `fitting.py`, etc.
- Clear purpose at a glance
- Multiple ops files per workflow if needed (e.g., autocalibration has training, inference, testing)
- Shared ops in dedicated locations (`common_ops.py`, `sensor_ops.py`)

______________________________________________________________________

### 2. Job Definition Location

**Strategy**: Define jobs in workflow folders, import in definitions.py

**Structure**:

```
flowanalyzer/
├── datasets/
│   ├── ops/
│   │   └── generation.py          # Ops for dataset generation
│   └── jobs.py                     # Job definition(s)
├── fingerprint/
│   ├── ops/
│   │   ├── fitting.py              # Fitting ops
│   │   └── inference.py            # Inference ops
│   └── jobs.py                     # Both fitting and inference jobs
├── autocalibration/
│   ├── ops/
│   │   ├── training.py             # Training ops
│   │   ├── inference.py            # Inference ops (shared with testing)
│   │   └── testing.py              # Testing/evaluation ops
│   └── jobs.py                     # All 3 AC jobs
└── definitions.py                   # Import all jobs, create defs
```

**In workflow `jobs.py`**:

```python
"""Job definitions for fingerprint workflows."""

from dagster import job

from flowanalyzer.fingerprint.ops.fitting import (
    collect_sensor_files_op,
    fit_normalization_parameters_op,
    ...
)
from flowanalyzer.fingerprint.ops.inference import (
    compute_fingerprints_op,
    load_fingerprint_model_op,
    ...
)


@job
def job_fingerprint_fitting_ops():
    """Job to fit fingerprint model parameters."""
    sensor_files = collect_sensor_files_op()
    norm_params = fit_normalization_parameters_op(sensor_files)
    ...


@job
def job_fingerprint_inference_ops():
    """Job to compute fingerprints from sensor data."""
    config = load_sensor_configuration_op()
    sensor_files = collect_sensor_files_op(config)
    ...
```

**In `definitions.py`**:

```python
from flowanalyzer.datasets.jobs import job_generate_dataset_ops
from flowanalyzer.fingerprint.jobs import (
    job_fingerprint_fitting_ops,
    job_fingerprint_inference_ops,
)
from flowanalyzer.autocalibration.jobs import (
    job_autocalibration_train_ops,
    job_autocalibration_inference_ops,
    job_autocalibration_test_ops,
)
...

def get_job_list():
    return [
        # Keep old asset jobs during migration
        job_generate_dataset,
        job_fingerprint_fitting,
        ...
        
        # New op jobs
        job_generate_dataset_ops,
        job_fingerprint_fitting_ops,
        job_fingerprint_inference_ops,
        ...
    ]
```

**Rationale**:

- Jobs stay with their workflows (better cohesion)
- definitions.py remains clean (just imports)
- Easy to find job definitions
- Supports multiple jobs per workflow
- Clear separation of concerns

______________________________________________________________________

### 3. Shared Ops Implementation

Keep the SHARED_OPS_STRATEGY.md exactly as is. It correctly identifies:

**Created in Phase 1**:

- `flowanalyzer/data/ops/common_ops.py`
  - `collect_sensor_files_op` (used in 7 phases)

**Created in Phase 4**:

- `flowanalyzer/automation/ops/sensor_ops.py`
  - `load_sensor_configuration_op` (used in 3 sensor phases)

**Created in Phase 6**:

- `flowanalyzer/autocalibration/ops/inference.py`
  - 8 inference ops (reused in Phase 7)

This is optimal and should not change.

______________________________________________________________________

## Updated Phase File Structure

Each phase file should specify:

1. **Op files to create** with descriptive names
1. **Job file to create** (`<workflow>/jobs.py`)
1. **Shared ops to import** (if applicable)
1. **Dependencies** on previous phases

Example update for Phase 1:

```markdown
## Target Structure

### New Files

**Shared Ops**: `flowanalyzer/data/ops/common_ops.py`
- `collect_sensor_files_op` (will be reused in Phases 3, 4, 11, 12, 13, 15)

**Workflow Ops**: `flowanalyzer/datasets/ops/generation.py`
- `compute_normalization_parameters_op`
- `preprocess_dataset_op`
- `load_test_references_op`

**Job Definition**: `flowanalyzer/datasets/jobs.py`
- `job_generate_dataset_ops`

**Import in**: `flowanalyzer/definitions.py`
```

______________________________________________________________________

## Decision Summary

✅ **Keep SHARED_OPS_STRATEGY.md** - It's excellent and comprehensive\
✅ **Use descriptive op file names** - `training.py`, `inference.py`, `fitting.py`, etc.\
✅ **Create `<workflow>/jobs.py`** - Job definitions in workflow folders\
✅ **Import jobs in definitions.py** - Keep definitions.py as aggregator\
✅ **Follow phase order** - Critical for shared ops dependencies

______________________________________________________________________

## Next Steps

1. Update all 15 phase files with:

   - Correct op file names
   - Job file location
   - Shared op import details
   - Clear dependencies

1. Update main migration plan with refined structure

1. Keep SHARED_OPS_STRATEGY.md as reference document
