# Phase 7 Update: Autocalibration Test Job

**Job**: `job_autocalibration_test` → `job_autocalibration_test_ops`\
**Sensor Triggered**: No\
**Impact Level**: **MEDIUM**\
**Reason**: Inherits aggregation changes from Phase 6

______________________________________________________________________

## Changes from Main Merge

### Inherited Changes (from Phase 6)

Phase 7 (test) shares most ops with Phase 6 (inference). All aggregation-related changes
from Phase 6 apply here:

| Change                               | Description                           | Source         |
| ------------------------------------ | ------------------------------------- | -------------- |
| `load_aggregation_parameters_op`     | NEW op to load aggregation params     | Phase 6 update |
| `aggregate_embeddings_inference_op`  | NEW op for inference-time aggregation | Phase 6 update |
| `preprocess_embeddings_inference_op` | MODIFIED to use aggregated embeddings | Phase 6 update |
| `estimate_flows_inference_op`        | MODIFIED to accept aggregation config | Phase 6 update |

### No Additional Changes

Phase 7 does not introduce new assets or modifications beyond those inherited from Phase 6.
The test job's additional functionality (evaluation, comparison with references) remains
unchanged.

______________________________________________________________________

## Updated Asset List (13 assets, was 11)

| #   | Asset Name                             | Status        | Notes                                   |
| --- | -------------------------------------- | ------------- | --------------------------------------- |
| 1   | `ac_embedding_files`                   | Unchanged     |                                         |
| 2   | `ac_embeddings_loaded`                 | Unchanged     |                                         |
| 3   | `ac_embedding_references`              | Unchanged     | Test-specific: load reference data      |
| 4   | `ac_load_model`                        | Unchanged     |                                         |
| 5   | `ac_embeddings_normalized`             | Unchanged     |                                         |
| 6   | **`ac_embeddings_aggregated`**         | **INHERITED** | From Phase 6 changes                    |
| 7   | **`ac_inference_aggregation_config`**  | **INHERITED** | From Phase 6 changes                    |
| 8   | `ac_embedding_outliers`                | Unchanged     |                                         |
| 9   | `ac_embeddings_preprocessed`           | **MODIFIED**  | Now uses aggregated embeddings          |
| 10  | `ac_embeddings_temperature_corrected`  | Unchanged     |                                         |
| 11  | `ac_flow_estimations`                  | **MODIFIED**  | Now uses aggregation config             |
| 12  | `ac_evaluation_results`                | Unchanged     | Test-specific: evaluation metrics       |
| 13  | `ac_aggregate_flowdata_with_reference` | Unchanged     | Test-specific: aggregation for analysis |

______________________________________________________________________

## Required Op Updates

### Ops to Import from Phase 6 (Updated)

All Phase 6 changes automatically apply when importing from `inference.py`:

```python
from flowanalyzer.autocalibration.ops.inference import (
    collect_embedding_files_op,
    load_embeddings_op,
    load_autocalibration_models_op,
    load_aggregation_parameters_op,  # NEW
    normalize_embeddings_op,
    aggregate_embeddings_inference_op,  # NEW
    detect_outliers_op,
    preprocess_embeddings_inference_op,  # MODIFIED
    apply_temperature_correction_op,
    estimate_flows_inference_op,  # MODIFIED
)
```

### Test-Specific Ops (Unchanged)

These ops remain in `autocalibration/ops/testing.py`:

```python
@op(required_resource_keys={"reference_storage"})
def load_embedding_references_op(
    context: OpExecutionContext,
    config: ReferenceConfig,
) -> dict[str, list[FlowData]]:
    """Load reference flow data for evaluation."""
    ...


@op(required_resource_keys={"output_storage"})
def evaluate_autocalibration_op(
    context: OpExecutionContext,
    flow_estimations: dict[str, list[FlowData]],
    references: dict[str, list[FlowData]],
) -> dict[str, float]:
    """Evaluate flow estimations against references."""
    ...


@op(required_resource_keys={"output_storage"})
def aggregate_flowdata_with_reference_op(
    context: OpExecutionContext,
    flow_estimations: dict[str, list[FlowData]],
    references: dict[str, list[FlowData]],
) -> pl.DataFrame:
    """Aggregate flow data with references for analysis."""
    ...
```

______________________________________________________________________

## Updated Job Definition

**File**: `flowanalyzer/autocalibration/jobs.py`

```python
@job(
    name=Jobnames.autocalibration_test_ops,
    description="Job to test autocalibration model against reference data.",
)
def job_autocalibration_test_ops():
    """Test autocalibration model against reference data."""
    embedding_files = collect_embedding_files_op()
    embeddings, _ = load_embeddings_op(embedding_files=embedding_files)

    # Load reference data (test-specific)
    embedding_references = load_embedding_references_op()

    (
        autocalibration_model,
        _,
        embedding_normalization_params,
        flow_normalization_params,
        _,
        preprocessing_params,
        temperature_correction_model,
        outlier_detection_model,
    ) = load_autocalibration_models_op()

    # NEW: Load aggregation parameters (from Phase 6 changes)
    aggregation_parameters = load_aggregation_parameters_op(
        autocalibration_model=autocalibration_model,
    )

    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings,
        embedding_normalization_params=embedding_normalization_params,
    )

    # NEW: Aggregate embeddings (from Phase 6 changes)
    aggregated_embeddings, aggregation_config = aggregate_embeddings_inference_op(
        normalized_embeddings=normalized_embeddings,
        aggregation_parameters=aggregation_parameters,
    )

    embedding_outliers = detect_outliers_op(
        normalized_embeddings=normalized_embeddings,
        outlier_detection_model=outlier_detection_model,
    )

    # CHANGED: Use aggregated embeddings
    preprocessed_embeddings = preprocess_embeddings_inference_op(
        aggregated_embeddings=aggregated_embeddings,
        preprocessing_params=preprocessing_params,
        autocalibration_model=autocalibration_model,
    )

    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )

    # CHANGED: Pass aggregation config
    flow_estimations = estimate_flows_inference_op(
        embedding_files=embedding_files,
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        embedding_outliers=embedding_outliers,
        autocalibration_model=autocalibration_model,
        flow_normalization_params=flow_normalization_params,
        aggregation_config=aggregation_config,
    )

    # Test-specific: Evaluate against references
    evaluate_autocalibration_op(
        flow_estimations=flow_estimations,
        references=embedding_references,
    )

    aggregate_flowdata_with_reference_op(
        flow_estimations=flow_estimations,
        references=embedding_references,
    )
```

______________________________________________________________________

## Implementation Checklist

- [ ] Verify Phase 6 ops are implemented and tested
- [ ] Update imports in `testing.py` to include new Phase 6 ops
- [ ] Update `job_autocalibration_test_ops` pipeline flow
- [ ] Update config YAML files with aggregation settings
- [ ] Update unit tests in `tests/unit/autocalibration/ops/test_testing.py`:
  - [ ] Test job with aggregation enabled
  - [ ] Test job with aggregation disabled
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI

______________________________________________________________________

## Notes

- **Dependencies**: Phase 7 implementation depends on Phase 6 completion
- Phase 7 reuses all inference ops from Phase 6 plus adds evaluation ops
- Aggregation parameters are loaded from the same trained model run
- Test job validates that aggregation works correctly with reference data
- Evaluation metrics should be consistent whether aggregation is enabled or disabled
