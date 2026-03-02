# Phase 6 Update: Autocalibration Inference Job

**Job**: `job_autocalibration_inference` → `job_autocalibration_inference_ops`\
**Sensor Triggered**: **YES**\
**Impact Level**: **HIGH**\
**Reason**: New aggregation multi-asset added, pipeline flow modified

______________________________________________________________________

## Changes from Main Merge

### New Assets Added

#### `ac_embeddings_aggregation` (multi-asset)

**From `assets_inference.py`**:

```python
@multi_asset(
    required_resource_keys={"output_storage", "set_configuration"},
    group_name="autocalibration_inference",
    outs={"ac_embeddings_aggregated": AssetOut(), "ac_inference_aggregation_config": AssetOut()},
)
def ac_embeddings_aggregation(
    context: AssetExecutionContext,
    ac_embeddings_normalized: list[Embedding],
    ac_loaded_model: AbstractAutoCalibrationModel | None,
    config: InferenceAggregationConfig,
):
    """Asset to aggregate embeddings."""
```

**Outputs**:

- `ac_embeddings_aggregated` - Aggregated embeddings
- `ac_inference_aggregation_config` - Configuration used for aggregation

**Dependencies**:

- Input: `ac_embeddings_normalized`, `ac_loaded_model`
- Config: `InferenceAggregationConfig`

### New Configuration

**`InferenceAggregationConfig`** (from `configs.py`):

```python
class InferenceAggregationConfig(Config):
    """Configuration for aggregating fingerprints."""

    apply_aggregation: bool = False
    aggregation_time: int = 15 * 60  # in seconds
```

### Modified Assets

#### `ac_embeddings_preprocessed`

**Changed dependency**: Now depends on `ac_embeddings_aggregated` instead of `ac_embeddings_normalized`

```python
# OLD
def ac_embeddings_preprocessed(
    ...,
    ac_embeddings_normalized: list[Embedding],
    ...
):

# NEW
def ac_embeddings_preprocessed(
    ...,
    ac_embeddings_aggregated: list[Embedding],  # CHANGED
    ...
):
```

#### `ac_flow_estimations`

**New dependency**: Now requires `ac_inference_aggregation_config`

```python
# OLD
def ac_flow_estimations(
    context,
    ac_embedding_files,
    ac_embeddings_temperature_corrected,
    ac_embedding_outliers,
    ac_loaded_model,
):

# NEW
def ac_flow_estimations(
    context,
    ac_embedding_files,
    ac_embeddings_temperature_corrected,
    ac_embedding_outliers,
    ac_loaded_model,
    ac_inference_aggregation_config: InferenceAggregationConfig,  # NEW
):
```

**Logic change**: When aggregation is applied, output files are based on aggregated embeddings:

```python
if ac_inference_aggregation_config.apply_aggregation:
    first_phase = next(iter(estimations.keys()))
    output_embedding_files = [
        embedding.source_file for embedding in ac_embeddings_temperature_corrected[first_phase]
    ]
else:
    output_embedding_files = ac_embedding_files
```

______________________________________________________________________

## Updated Asset List (11 assets, was 9)

| #   | Asset Name                            | Status       | Notes                          |
| --- | ------------------------------------- | ------------ | ------------------------------ |
| 1   | `sensor_configuration`                | Unchanged    | From automation module         |
| 2   | `ac_embedding_files`                  | Unchanged    |                                |
| 3   | `ac_embeddings_loaded`                | Unchanged    |                                |
| 4   | `ac_load_model`                       | Unchanged    |                                |
| 5   | `ac_embeddings_normalized`            | Unchanged    |                                |
| 6   | **`ac_embeddings_aggregated`**        | **NEW**      | Multi-asset output 1           |
| 7   | **`ac_inference_aggregation_config`** | **NEW**      | Multi-asset output 2           |
| 8   | `ac_embedding_outliers`               | Unchanged    |                                |
| 9   | `ac_embeddings_preprocessed`          | **MODIFIED** | Now uses aggregated embeddings |
| 10  | `ac_embeddings_temperature_corrected` | Unchanged    |                                |
| 11  | `ac_flow_estimations`                 | **MODIFIED** | Now uses aggregation config    |

______________________________________________________________________

## Required Op Updates

### New Op: `load_aggregation_parameters_op`

**Location**: `flowanalyzer/autocalibration/ops/inference.py`

```python
@op(required_resource_keys={"output_storage"})
def load_aggregation_parameters_op(
    context: OpExecutionContext,
    autocalibration_model: AbstractAutoCalibrationModel,
) -> AggregationParams:
    """Load aggregation parameters from trained model run.

    Args:
        context: Dagster op execution context.
        autocalibration_model: Loaded autocalibration model.

    Returns:
        Loaded aggregation parameters.
    """
    aggregation_parameters: AggregationParams = load_parameters_from_run(
        parameters_class=AggregationParams,
        run_id=autocalibration_model.run_id,
        subdir="",
        logger=context.log,
    )
    return aggregation_parameters
```

### New Op: `aggregate_embeddings_inference_op`

**Location**: `flowanalyzer/autocalibration/ops/inference.py`

```python
@op(
    required_resource_keys={"output_storage", "set_configuration"},
    out={"aggregated_embeddings": Out(), "aggregation_config": Out()},
)
def aggregate_embeddings_inference_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    aggregation_parameters: AggregationParams,
    config: InferenceAggregationConfig,
) -> tuple[list[Embedding], InferenceAggregationConfig]:
    """Aggregate embeddings during inference.

    Args:
        context: Dagster op execution context.
        normalized_embeddings: Normalized embeddings to aggregate.
        aggregation_parameters: Loaded aggregation parameters.
        config: Inference aggregation configuration.

    Returns:
        Tuple of (aggregated embeddings, aggregation config).
    """
    if context.resources.set_configuration:
        return [], config

    aggregated_embeddings = aggregation_parameters.apply(
        data=normalized_embeddings,
        apply_aggregation=config.apply_aggregation,
        aggregation_time=config.aggregation_time,
        logger=context.log,
    )

    return aggregated_embeddings, config
```

### Modified Op: `preprocess_embeddings_inference_op`

**Update required**: Accept aggregated embeddings instead of normalized

```python
@op(required_resource_keys={"output_storage", "set_configuration"})
def preprocess_embeddings_inference_op(
    context: OpExecutionContext,
    aggregated_embeddings: list[Embedding],  # CHANGED from normalized_embeddings
    preprocessing_params: CrossCorrPreprocessing | GramSchmidtPreprocessing | None,
    autocalibration_model: AbstractAutoCalibrationModel,
) -> dict[str, list[Embedding]]:
    """Apply preprocessing to aggregated embeddings."""
    # ... implementation using aggregated_embeddings
```

### Modified Op: `estimate_flows_inference_op`

**Update required**: Accept and use aggregation config

```python
@op(required_resource_keys={"output_storage", "set_configuration"})
def estimate_flows_inference_op(
    context: OpExecutionContext,
    embedding_files: list[EmatSensorDataFile],
    temperature_corrected_embeddings: dict[str, list[Embedding]],
    embedding_outliers: list[float],
    autocalibration_model: AbstractAutoCalibrationModel,
    flow_normalization_params: FlowNormalizationParams,
    aggregation_config: InferenceAggregationConfig,  # NEW parameter
) -> dict[str, list[FlowData]]:
    """Estimate flows with aggregation-aware file output."""

    # ... estimation logic ...

    # Use aggregation-aware output file selection
    if aggregation_config.apply_aggregation:
        first_phase = next(iter(estimations.keys()))
        output_embedding_files = [
            embedding.source_file for embedding in temperature_corrected_embeddings[first_phase]
        ]
    else:
        output_embedding_files = embedding_files

    # Save to files using output_embedding_files
    # ...
```

______________________________________________________________________

## Updated Job Definition

**File**: `flowanalyzer/autocalibration/jobs.py`

```python
@job(
    name=Jobnames.autocalibration_inference_ops,
    description="Job to estimate flows from fingerprints.",
)
def job_autocalibration_inference_ops():
    """Apply trained autocalibration model to estimate flows from sensor embeddings."""
    empty_processed_files_op()
    save_sensor_configuration_op()
    embedding_files = collect_embedding_files_op()
    embeddings, _ = load_embeddings_op(embedding_files=embedding_files)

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

    # NEW: Load aggregation parameters
    aggregation_parameters = load_aggregation_parameters_op(
        autocalibration_model=autocalibration_model,
    )

    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings,
        embedding_normalization_params=embedding_normalization_params,
    )

    # NEW: Aggregate embeddings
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
        aggregated_embeddings=aggregated_embeddings,  # CHANGED
        preprocessing_params=preprocessing_params,
        autocalibration_model=autocalibration_model,
    )

    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )

    # CHANGED: Pass aggregation config
    estimate_flows_inference_op(
        embedding_files=embedding_files,
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        embedding_outliers=embedding_outliers,
        autocalibration_model=autocalibration_model,
        flow_normalization_params=flow_normalization_params,
        aggregation_config=aggregation_config,  # NEW
    )
```

______________________________________________________________________

## Updated Pipeline Flow

```
                 collect_embedding_files_op
                           │
                           ▼
                    load_embeddings_op
                           │
              ┌────────────┴────────────┐
              │                         │
              ▼                         ▼
    load_autocalibration_models_op   (embeddings)
              │                         │
              │                         ▼
              │               normalize_embeddings_op
              │                         │
              │    ┌────────────────────┤
              │    │                    │
              ▼    ▼                    ▼
    load_aggregation_parameters_op  detect_outliers_op
              │                         │
              └─────────┐               │
                        ▼               │
         aggregate_embeddings_inference_op  (NEW)
                        │               │
                        ▼               │
         preprocess_embeddings_inference_op
                        │               │
                        ▼               │
         apply_temperature_correction_op
                        │               │
                        └───────┬───────┘
                                │
                                ▼
                   estimate_flows_inference_op
                        (with aggregation_config)
```

______________________________________________________________________

## Sensor Considerations

The sensor (`autocalibration_inference_sensor`) should remain largely unchanged, but verify:

1. The run config structure supports the new `InferenceAggregationConfig`
1. Config files in `configuration_storage` include aggregation settings
1. The sensor correctly handles aggregated output files

**Config file update needed** (`configs/jobs/autocalibration/22_job_autocalibration_inference.yaml`):

```yaml
ops:
  aggregate_embeddings_inference_op:
    config:
      apply_aggregation: false
      aggregation_time: 900  # 15 minutes
```

______________________________________________________________________

## Implementation Checklist

- [ ] Add `load_aggregation_parameters_op` to `inference.py`
- [ ] Add `aggregate_embeddings_inference_op` to `inference.py`
- [ ] Update `preprocess_embeddings_inference_op` signature
- [ ] Update `estimate_flows_inference_op` with aggregation config
- [ ] Update `job_autocalibration_inference_ops` pipeline flow
- [ ] Update config YAML files with aggregation settings
- [ ] Update unit tests in `tests/unit/autocalibration/ops/test_inference.py`:
  - [ ] Test `load_aggregation_parameters_op`
  - [ ] Test `aggregate_embeddings_inference_op`
  - [ ] Test `estimate_flows_inference_op` with aggregation
- [ ] **Write concurrency test** (2+ configs simultaneously)
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test sensor triggering in Dagster UI

______________________________________________________________________

## Notes

- Aggregation parameters are loaded from the trained model's MLflow run
- The `AggregationParams.apply()` method handles inference-time aggregation
- When `apply_aggregation=False`, embeddings pass through unchanged
- Output file selection is now aggregation-aware to avoid duplicate writes
- These changes will also affect Phase 7 (test job) which imports from inference.py
