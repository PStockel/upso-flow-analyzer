# Asset to Op Migration Plan

## Overview

This document outlines the migration strategy for converting all Dagster asset-based jobs to op-based jobs in the upso-flow-analyzer repository.

**Motivation**: Asset-based jobs experience race conditions when running concurrently with different configurations (e.g., different sensors/experiments). Assets are singleton data artifacts identified by keys, causing conflicts when multiple sensor triggers try to materialize the same assets simultaneously.

**Solution**: Op-based jobs are process-oriented and stateless, allowing multiple concurrent executions with different configurations without conflicts.

______________________________________________________________________

## Migration Principles

### Code Organization

**Refined Structure** (see [Refinement Analysis](./migration/REFINEMENT_ANALYSIS.md)):

**Op File Naming**: Use descriptive names, NOT generic `job_ops.py`

- ✅ `flowanalyzer/fingerprint/ops/inference.py`
- ✅ `flowanalyzer/backbone/ops/training.py`
- ❌ `flowanalyzer/fingerprint/ops/job_ops.py` (too generic)

**Job Definitions**: Create `<workflow>/jobs.py` files

- Example: `flowanalyzer/fingerprint/jobs.py` contains all fingerprint jobs
- Import into `definitions.py`: `from flowanalyzer.fingerprint.jobs import job_fingerprint_fitting_ops`
- Keeps `definitions.py` clean and focused

**Shared Ops**: Created once, imported by multiple phases

- `flowanalyzer/data/ops/common_ops.py` - `collect_sensor_files_op` (used in 7 phases)
- `flowanalyzer/automation/ops/sensor_ops.py` - `load_sensor_configuration_op` (used in 3 phases)
- `flowanalyzer/autocalibration/ops/inference.py` - inference ops (shared between Phases 6 & 7)

**Naming Conventions**:

- Ops: Process-oriented, verb-based with `_op` suffix
  - `collect_sensor_files_op`, `compute_normalization_parameters_op`
- Jobs: Descriptive of workflow with temporary `_ops` suffix
  - `job_generate_dataset_ops` → `job_generate_dataset` (final)
- Configs: Clear scope with `OpConfig` suffix
  - `DatasetGenerationOpConfig`

### Resource Handling

Use **Approach A** (resource keys) for consistency:

```python
@op(required_resource_keys={"emat_input_storage", "output_storage"})
def collect_sensor_files_op(context: OpExecutionContext, config: ConfigType):
    storage = context.resources.emat_input_storage
    ...
```

### Code Reuse Strategy

1. **Maximize reuse** of existing business logic functions
1. **Thin wrappers**: Ops wrap existing functions from `ops/` directories
1. **No duplication**: Assets and ops share underlying implementation
1. **Extract common patterns**: File loading, model loading, storage operations
1. **Share common ops**: See [Shared Ops Strategy](./migration/SHARED_OPS_STRATEGY.md) for details

**Key Shared Ops** (created once, imported by multiple phases):

- `collect_sensor_files_op` - Created in Phase 1, used in 7 phases
- `load_sensor_configuration_op` - Created in Phase 4, used in 3 sensor-triggered phases
- Autocalibration inference ops - Created in Phase 6, imported by Phase 7

Example:

```python
# Existing function in datasets/ops/preprocessing.py
def preprocess_sensor_files(...):
    """Business logic"""
    ...

# Op wrapper in datasets/ops/generation.py
@op
def preprocess_dataset_op(context: OpExecutionContext, sensor_files, ...):
    return preprocess_sensor_files(sensor_files, ...)
```

### Clean Code Requirements

- ✅ Single Responsibility per op
- ✅ Type hints everywhere (Python 3.13+ syntax)
- ✅ Google-style docstrings
- ✅ Error handling with `from error`
- ✅ Absolute imports only
- ✅ PEP 8 compliance (ruff enforced)

______________________________________________________________________

## Migration Phases

Execute in priority order. Each phase includes:

1. Create ops in descriptive files (e.g., `<workflow>/ops/training.py`, `<workflow>/ops/inference.py`)
1. Create/extend job definitions in `<workflow>/jobs.py`
1. Import jobs into `definitions.py` with `_ops` suffix
1. Create/update config schemas
1. Write unit tests for each op
1. Write integration test for job
1. Update sensors (if applicable)
1. Run pre-commit hooks
1. Commit changes

### Phase Order

| Phase | Job Name                        | Sensor Triggered | Details                                                      |
| ----- | ------------------------------- | ---------------- | ------------------------------------------------------------ |
| 1     | `job_generate_dataset`          | No               | [Phase 1](./migration/phase_01_dataset_generation.md)        |
| 2     | `job_backbone_training`         | No               | [Phase 2](./migration/phase_02_backbone_training.md)         |
| 3     | `job_fingerprint_fitting`       | No               | [Phase 3](./migration/phase_03_fingerprint_fitting.md)       |
| 4     | `job_fingerprint_inference`     | **Yes**          | [Phase 4](./migration/phase_04_fingerprint_inference.md)     |
| 5     | `job_autocalibration_train`     | No               | [Phase 5](./migration/phase_05_autocalibration_train.md)     |
| 6     | `job_autocalibration_inference` | **Yes**          | [Phase 6](./migration/phase_06_autocalibration_inference.md) |
| 7     | `job_autocalibration_test`      | No               | [Phase 7](./migration/phase_07_autocalibration_test.md)      |
| 8     | `job_preprocess_reference`      | No               | [Phase 8](./migration/phase_08_preprocess_reference.md)      |
| 9     | `job_preprocess_gaslift`        | No               | [Phase 9](./migration/phase_09_preprocess_gaslift.md)        |
| 10    | `job_pretrained_backbone`       | No               | [Phase 10](./migration/phase_10_pretrained_backbone.md)      |
| 11    | `job_emlichheim_fitting`        | No               | [Phase 11](./migration/phase_11_emlichheim_fitting.md)       |
| 12    | `job_emlichheim_inference`      | **Yes**          | [Phase 12](./migration/phase_12_emlichheim_inference.md)     |
| 13    | `job_datahandler_emulation`     | No               | [Phase 13](./migration/phase_13_datahandler_emulation.md)    |
| 14    | `job_fp_model_export_onnx`      | No               | [Phase 14](./migration/phase_14_fp_model_export_onnx.md)     |
| 15    | `job_flowfeature_fitting`       | No               | [Phase 15](./migration/phase_15_flowfeature_fitting.md)      |
| 16    | `job_flowfeature_inference`     | **Yes**          | [Phase 16](./migration/phase_16_flowfeature_inference.md)    |

______________________________________________________________________

## Testing Strategy

### Unit Tests (Per Op)

```python
def test_collect_sensor_files_op():
    """Test sensor file collection op with valid inputs."""
    # Arrange
    config = EmatSensorFilesConfig(...)

    # Act
    result = collect_sensor_files_op(mock_context, config)

    # Assert
    assert len(result) > 0
```

### Integration Tests (Full Job)

```python
def test_dataset_generation_op_job():
    """Test full dataset generation op job execution."""
    result = dataset_generation_op_job.execute_in_process(run_config={...})
    assert result.success
```

### Concurrency Tests (Sensor-triggered Jobs)

```python
def test_concurrent_fingerprint_inference():
    """Test multiple concurrent runs with different configs."""
    # Launch concurrent runs with different sensor_ids
    # Verify no race conditions
```

______________________________________________________________________

## Rollout Strategy

1. **Parallel Operation**: Keep both asset and op jobs during migration

   - Asset jobs: original names
   - Op jobs: `_ops` suffix

1. **Per-Phase Cutover**:

   - Complete phase implementation
   - Test thoroughly (unit + integration + concurrency if sensor-triggered)
   - Update sensors immediately to use `_ops` job
   - Commit phase completion

1. **Final Cleanup** (before merge):

   - Remove all asset job definitions
   - Remove `_ops` suffix from all op jobs
   - Update all sensors to use final job names
   - Update `Jobnames` class
   - Final testing pass
   - Commit cleanup

1. **Rollback Plan**: Git revert if issues arise

______________________________________________________________________

## Validation Checklist

After completing all 16 phases, verify:

- [ ] All 16 jobs migrated to ops
- [ ] All sensor-triggered jobs tested with concurrent execution
- [ ] No code duplication between asset and op implementations
- [ ] All tests passing (`make test`)
- [ ] Pre-commit hooks pass (`uv run pre-commit run --all-files`)
- [ ] Dagster UI shows all jobs correctly
- [ ] All 4 sensor-triggered jobs updated:
  - [ ] `fingerprint_inference_sensor`
  - [ ] `autocalibration_inference_sensor`
  - [ ] `emlichheim_inference_sensor`
  - [ ] `flowfeature_inference_sensor`
- [ ] Asset jobs removed
- [ ] `_ops` suffix removed from all jobs
- [ ] Documentation updated

______________________________________________________________________

## Post-Migration Benefits

1. **No race conditions**: Concurrent execution with different configs
1. **Clearer semantics**: Ops emphasize process over data artifacts
1. **Better scalability**: Process multiple EMAT sensors in parallel
1. **Simplified debugging**: Clearer execution graph per run
1. **Consistent pattern**: All jobs follow same structure

______________________________________________________________________

## Migration Timeline

Estimated time per phase: 1-2 hours (including testing)

- Simple jobs (1-3 assets): ~1 hour
- Complex jobs (5+ assets): ~2 hours
- Sensor-triggered jobs: +30min for sensor update/testing

Total estimated time: 20-25 hours

______________________________________________________________________

## Refined Migration Structure Summary

### Shared Ops Created Across Phases

See [SHARED_OPS_STRATEGY.md](./migration/SHARED_OPS_STRATEGY.md) for full details.

**Phase 1**: Creates `flowanalyzer/data/ops/common_ops.py`

- `collect_sensor_files_op` - Used in Phases 1, 3, 4, 11, 12, 13, 15 (7 total)

**Phase 4**: Creates `flowanalyzer/automation/ops/sensor_ops.py`

- `load_sensor_configuration_op` - Used in Phases 4, 6, 12 (3 sensor-triggered jobs)

**Phase 6**: Creates `flowanalyzer/autocalibration/ops/inference.py`

- 8 inference ops shared with Phase 7 (test job imports these)

### Op File Naming Pattern

| Workflow               | Op File                                                   | Job File  | Description              |
| ---------------------- | --------------------------------------------------------- | --------- | ------------------------ |
| `datasets`             | `ops/generation.py`                                       | `jobs.py` | Dataset generation ops   |
| `backbone`             | `ops/training.py`                                         | `jobs.py` | Backbone training ops    |
| `fingerprint`          | `ops/fitting.py`, `ops/inference.py`                      | `jobs.py` | FP fitting & inference   |
| `autocalibration`      | `ops/training.py`, `ops/inference.py`, `ops/testing.py`   | `jobs.py` | AC train/infer/test      |
| `preprocess_reference` | `ops/preprocessing.py`                                    | `jobs.py` | Reference preprocessing  |
| `preprocess_gaslift`   | `ops/preprocessing.py`                                    | `jobs.py` | Gaslift preprocessing    |
| `model`                | `ops/registration.py`                                     | `jobs.py` | Model registration       |
| `emlichheim`           | `ops/fitting.py`, `ops/inference.py`                      | `jobs.py` | Emlichheim fit & infer   |
| `features`             | `ops/extraction.py`                                       | `jobs.py` | Feature extraction       |
| `flowregime`           | `ops/estimation.py`, `ops/fitting.py`, `ops/inference.py` | `jobs.py` | Flow feature fit & infer |
| `export`               | `ops/onnx_export.py`                                      | `jobs.py` | ONNX export              |

### Key Dependencies

- **Phases 3, 4, 11, 12, 13, 14** depend on Phase 1 (`collect_sensor_files_op`)
- **Phases 6, 12, 16** depend on Phase 4 (`load_sensor_configuration_op`)
- **Phase 7** depends on Phase 6 (autocalibration inference ops)
- **Phases 15, 16** share ops from `flowregime/ops/estimation.py`

This refined structure eliminates duplication while maintaining clear, descriptive naming throughout the codebase.
