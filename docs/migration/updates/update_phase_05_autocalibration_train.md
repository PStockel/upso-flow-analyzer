# Phase 5 Update: Autocalibration Training Job

**Job**: `job_autocalibration_train` → `job_autocalibration_train_ops`\
**Impact Level**: **HIGH**\
**Reason**: New aggregation parameters asset added to pipeline

______________________________________________________________________

## Changes from Main Merge

### New Asset Added

**`ac_aggregation_parameters`** (from `assets_train.py`):

```python
@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="autocalibration_train",
)
@with_mlflow_parameter_saving
def ac_aggregation_parameters(
    context: AssetExecutionContext,
    ac_embeddings_normalized_train: list[Embedding],
    config: AggregationConfig,
):
    """Asset to fit aggregation parameters."""
```

**Dependencies**:

- Input: `ac_embeddings_normalized_train`
- Output: `AggregationParams`
- Used by: `ac_aggregate_embeddings_with_reference`

### Modified Assets

#### `ac_embedding_references_filtered`

**Config changes** in `ReferencePreprocessingConfig`:

| Parameter                | Old                       | New                          |
| ------------------------ | ------------------------- | ---------------------------- |
| `apply_preprocessing`    | `bool = True`             | **REMOVED**                  |
| `apply_outlier_removal`  | -                         | **NEW**: `bool = True`       |
| `apply_moving_average`   | -                         | **NEW**: `bool = True`       |
| `filter_window_duration` | -                         | **NEW**: `int = 4 * 60 * 60` |
| `mad_outlier_threshold`  | `float = 3.0` (unchanged) | `float = 3.0`                |

**Function signature change** in `filter_reference()`:

```python
# OLD
filter_reference(
    flowdata_list=...,
    max_time_diff=...,
    mad_threshold=...,
    logger=...,
)

# NEW
filter_reference(
    flowdata_list=...,
    apply_outlier_removal=...,  # NEW
    max_time_diff=...,
    mad_outlier_threshold=...,  # RENAMED from mad_threshold
    apply_moving_average=...,  # NEW
    filter_window_duration=...,  # NEW
    logger=...,
)
```

#### `ac_aggregate_embeddings_with_reference`

**Changed from**: Accepts `AggregationConfig` directly\
**Changed to**: Accepts `ac_aggregation_parameters: AggregationParams` as input

```python
# OLD signature
def ac_aggregate_embeddings_with_reference(
    ...,
    config: AggregationConfig,
):

# NEW signature
def ac_aggregate_embeddings_with_reference(
    ...,
    ac_aggregation_parameters: AggregationParams,
):
```

______________________________________________________________________

## Updated Asset List (16 assets, was 15)

| #   | Asset Name                                  | Status       | Notes                       |
| --- | ------------------------------------------- | ------------ | --------------------------- |
| 1   | `ac_embedding_files`                        | Unchanged    |                             |
| 2   | `ac_load_embeddings_train`                  | Unchanged    |                             |
| 3   | `ac_embedding_references`                   | Unchanged    |                             |
| 4   | `ac_embedding_references_filtered`          | **MODIFIED** | New filtering parameters    |
| 5   | `ac_embedding_normalization_parameters`     | Unchanged    |                             |
| 6   | `ac_flow_normalization_parameters`          | Unchanged    |                             |
| 7   | `ac_references_normalized_train`            | Unchanged    |                             |
| 8   | `ac_embeddings_normalized_train`            | Unchanged    |                             |
| 9   | **`ac_aggregation_parameters`**             | **NEW**      | Fit aggregation params      |
| 10  | `ac_aggregate_embeddings_with_reference`    | **MODIFIED** | Now uses aggregation params |
| 11  | `ac_preprocessing`                          | Unchanged    |                             |
| 12  | `ac_embeddings_preprocessed_train`          | Unchanged    |                             |
| 13  | `ac_temperature_correction_model`           | Unchanged    |                             |
| 14  | `ac_embeddings_temperature_corrected_train` | Unchanged    |                             |
| 15  | `ac_outlier_detection_model`                | Unchanged    |                             |
| 16  | `ac_model`                                  | Unchanged    |                             |

______________________________________________________________________

## Required Op Updates

### New Op: `fit_aggregation_parameters_op`

**Location**: `flowanalyzer/autocalibration/ops/training.py`

```python
@op(required_resource_keys={"output_storage", "mlflow_resource"})
@with_mlflow_parameter_saving
def fit_aggregation_parameters_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    config: AggregationConfig,
) -> AggregationParams:
    """Fit aggregation parameters from normalized embeddings.

    Args:
        context: Dagster op execution context.
        normalized_embeddings: List of normalized embeddings.
        config: Aggregation configuration.

    Returns:
        Fitted aggregation parameters.
    """
    run_config = get_run_config(context)
    one_model_for_all = run_config["ops"]["train_autocalibration_model_op"]["config"].get(
        "one_model_for_all", True
    )

    if config.combine_to_liquid or one_model_for_all:
        aligned_timestamps = True
        context.log.info(
            "For combining to liquid phase or using only one model for all phases, "
            "timestamps have to be aligned."
        )
    else:
        aligned_timestamps = config.aligned_timestamps_between_phases

    aggregation_parameters = AggregationParams(
        hist_minmax_metric=config.hist_minmax_metric,
        add_histogram_features=config.add_histogram_features,
        n_hist_bins=config.n_hist_bins,
        combine_to_liquid=config.combine_to_liquid,
        aligned_timestamps_between_phases=aligned_timestamps,
        separator_sampling_time=config.separator_sampling_time,
    )
    aggregation_parameters.update(
        data=normalized_embeddings,
        logger=context.log,
    )

    return aggregation_parameters
```

### Modified Op: `filter_embedding_references_op`

**Update required**: Add new parameters to config and function call

```python
@op(required_resource_keys={"output_storage"})
def filter_embedding_references_op(
    context: OpExecutionContext,
    embedding_references: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    """Filter embedding references with updated parameters."""

    prefiltered_references = {}
    context.log.info("Applying prefiltering to reference data.")

    for phase, flowdata_list in embedding_references.items():
        prefiltered_references[phase] = filter_reference(
            flowdata_list=flowdata_list,
            apply_outlier_removal=config.apply_outlier_removal,  # NEW
            max_time_diff=config.max_time_diff,
            mad_outlier_threshold=config.mad_outlier_threshold,  # RENAMED
            apply_moving_average=config.apply_moving_average,  # NEW
            filter_window_duration=config.filter_window_duration,  # NEW
            logger=context.log,
        )

    return prefiltered_references
```

### Modified Op: `aggregate_embeddings_with_references_op`

**Update required**: Accept `AggregationParams` instead of `AggregationConfig`

```python
@op(
    required_resource_keys={"mlflow_resource"},
    out={
        "aggregated_embeddings": Out(),
        "aggregated_references": Out(),
        "aggregation_times": Out(),
    },
)
def aggregate_embeddings_with_references_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    filtered_references: dict[str, list[FlowData]],
    aggregation_parameters: AggregationParams,  # CHANGED from config
) -> tuple[dict[str, list[Embedding]], dict[str, list[FlowData]], dict]:
    """Aggregate embeddings with references using fitted parameters."""

    context.log.info(
        f"Aggregating {len(normalized_embeddings)} embeddings with "
        f"{len(filtered_references)} reference data items."
    )

    # Use aggregation_parameters.apply_to_embeddings() instead of aggregate_embeddings_to_reference()
    embeddings_aggregated, references_aggregated = aggregation_parameters.apply_to_embeddings(
        data=normalized_embeddings,
        reference_flowdata=filtered_references,
        logger=context.log,
    )

    return embeddings_aggregated, references_aggregated, {}
```

______________________________________________________________________

## Updated Job Definition

**File**: `flowanalyzer/autocalibration/jobs.py`

```python
@job(
    name=Jobnames.autocalibration_train_ops,
    description="Job to train autocalibration model for flow estimation",
)
def job_autocalibration_train_ops():
    """Train autocalibration model for flow estimation."""
    embedding_files = collect_embedding_files_op()
    embeddings_loaded, embedding_model_dict = load_embeddings_op(embedding_files=embedding_files)
    embedding_references = load_embedding_references_op(embedding_files=embedding_files)

    # Filter references with new parameters
    filtered_references = filter_embedding_references_op(embedding_references=embedding_references)

    # Normalize embeddings
    embedding_normalization_params = fit_embedding_normalization_op(
        embeddings_loaded=embeddings_loaded
    )
    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings_loaded,
        embedding_normalization_params=embedding_normalization_params,
    )

    # NEW: Fit aggregation parameters
    aggregation_parameters = fit_aggregation_parameters_op(
        normalized_embeddings=normalized_embeddings,
    )

    # Aggregate using fitted parameters
    aggregated_embeddings, aggregated_references, _ = aggregate_embeddings_with_references_op(
        normalized_embeddings=normalized_embeddings,
        filtered_references=filtered_references,
        aggregation_parameters=aggregation_parameters,  # CHANGED
    )

    # Rest of pipeline unchanged...
    _, preprocessing_parameters = fit_preprocessing_op(
        aggregated_embeddings=aggregated_embeddings,
        aggregated_references=aggregated_references,
    )

    preprocessed_embeddings = apply_preprocessing_op(
        aggregated_embeddings=aggregated_embeddings,
        preprocessing_parameters=preprocessing_parameters,
    )

    flow_normalization_params = fit_flow_normalization_op(flow_references=aggregated_references)

    aggregated_normalized_references = normalize_references_op(
        flow_references=aggregated_references,
        flow_normalization_parameters=flow_normalization_params,
    )

    temperature_correction_model = fit_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings
    )
    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )

    fit_outlier_detection_op(normalized_embeddings=normalized_embeddings)

    train_autocalibration_model_op(
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        normalized_references=aggregated_normalized_references,
        embedding_model_dict=embedding_model_dict,
    )
```

______________________________________________________________________

## Implementation Checklist

- [ ] Add `fit_aggregation_parameters_op` to `training.py`
- [ ] Update `filter_embedding_references_op` with new parameters
- [ ] Update `aggregate_embeddings_with_references_op` to accept `AggregationParams`
- [ ] Update `job_autocalibration_train_ops` pipeline flow
- [ ] Update unit tests in `tests/unit/autocalibration/ops/test_training.py`:
  - [ ] Test `fit_aggregation_parameters_op`
  - [ ] Test `filter_embedding_references_op` with new params
  - [ ] Test `aggregate_embeddings_with_references_op` with `AggregationParams`
- [ ] Run integration test
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI

______________________________________________________________________

## Notes

- The aggregation parameters are now fitted and saved, allowing reuse in inference
- This change enables consistent aggregation between training and inference
- The `AggregationParams` class is in `flowanalyzer/autocalibration/ops/aggregation.py`
- Aggregation parameters are logged to MLflow via `@with_mlflow_parameter_saving`
