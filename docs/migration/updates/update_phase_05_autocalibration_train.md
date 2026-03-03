# Phase 5 Update: Autocalibration Training Job (Revised)

**Job**: `job_autocalibration_train` → `job_autocalibration_train_ops`\
**Impact Level**: **HIGH**\
**Reason**: New aggregation parameters fitting + reference filtering updates

______________________________________________________________________

## Overview

This document details required changes to align the op-based implementation with
asset changes from the main branch merge. The current ops implementation uses an
outdated approach and must be updated to match the new asset behavior.

______________________________________________________________________

## Summary of Changes from Main Merge

### 1. New Asset: `ac_aggregation_parameters`

A new asset has been added that fits aggregation parameters from normalized embeddings:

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
) -> AggregationParams:
```

**Key Points:**

- Takes normalized embeddings as input (not raw embeddings)
- Returns `AggregationParams` (fitted parameters, not just config)
- Parameters are saved to MLflow via `@with_mlflow_parameter_saving`
- Used by both aggregation and preprocessing ops

### 2. Updated `ReferencePreprocessingConfig`

The config structure has changed:

| Parameter                | Old                       | New                          |
| ------------------------ | ------------------------- | ---------------------------- |
| `apply_preprocessing`    | `bool = True`             | **REMOVED**                  |
| `apply_outlier_removal`  | -                         | **NEW**: `bool = True`       |
| `apply_moving_average`   | -                         | **NEW**: `bool = True`       |
| `filter_window_duration` | -                         | **NEW**: `int = 4 * 60 * 60` |
| `mad_outlier_threshold`  | `float = 3.0` (unchanged) | `float = 3.0`                |

### 3. Updated `filter_reference()` Function

```python
# OLD signature
def filter_reference(
    flowdata_list: list[FlowData],
    max_time_diff: float,
    mad_threshold: float,  # OLD parameter name
    logger: Logger | None,
) -> list[FlowData]:

# NEW signature
def filter_reference(
    flowdata_list: list[FlowData],
    apply_outlier_removal: bool,   # NEW
    max_time_diff: float,
    mad_outlier_threshold: float,  # RENAMED from mad_threshold
    apply_moving_average: bool,    # NEW
    filter_window_duration: float, # NEW
    logger: Logger | None,
) -> list[FlowData]:
```

### 4. Updated `ac_aggregate_embeddings_with_reference`

Changed from config-based to parameter-based approach:

```python
# OLD - accepted AggregationConfig, did fitting internally
def ac_aggregate_embeddings_with_reference(
    ...,
    config: AggregationConfig,
):

# NEW - accepts pre-fitted AggregationParams
def ac_aggregate_embeddings_with_reference(
    ...,
    ac_aggregation_parameters: AggregationParams,
):
```

### 5. Updated `ac_preprocessing`

Now requires `aggregation_parameters` for feature index logging:

```python
def ac_preprocessing(
    ...,
    ac_aggregation_parameters: AggregationParams,  # NEW dependency
    ac_embedding_model_dict: dict,                  # NEW dependency
    config: AcPreprocessingConfig,
):
```

______________________________________________________________________

## Current State Analysis

### Current `ops/training.py` Issues

| Component                                 | Current State                           | Required State                                |
| ----------------------------------------- | --------------------------------------- | --------------------------------------------- |
| `fit_aggregation_parameters_op`           | **Missing**                             | Must be created                               |
| `filter_embedding_references_op`          | Uses old `mad_threshold` parameter      | Use new `filter_reference()` signature        |
| `aggregate_embeddings_with_references_op` | Uses `AggregationConfig` + old function | Use `AggregationParams.apply_to_embeddings()` |
| `fit_preprocessing_op`                    | Missing `aggregation_parameters` input  | Add for `log_feature_indices()`               |

### Current `jobs.py` Issues

| Component                       | Current State                           | Required State                        |
| ------------------------------- | --------------------------------------- | ------------------------------------- |
| `job_autocalibration_train_ops` | Missing `fit_aggregation_parameters_op` | Add after normalize, before aggregate |

______________________________________________________________________

## Updated Asset Flow (16 assets)

```
ac_embedding_files
    ├── ac_embeddings_loaded_train ─┬── ac_embedding_normalization_parameters
    │                               │           │
    │                               └───────────┴── ac_embeddings_normalized_train
    │                                                       │
    │                                                       ├── ac_aggregation_parameters [NEW]
    │                                                       │           │
    └── ac_embedding_references                             │           │
                │                                           │           │
                └── ac_embedding_references_filtered ───────┴───────────┤
                            │                                           │
                            │    ┌──────────────────────────────────────┘
                            │    │
                            └────┴── ac_aggregate_embeddings_with_reference
                                            ├── ac_embeddings_aggregated_with_reference
                                            └── ac_references_aggregated_to_embeddings
                                                        │
                                                        ├── ac_flow_normalization_parameters
                                                        │           │
                                                        │           └── ac_references_normalized_train
                                                        │
                                                        └── ac_preprocessing [MODIFIED: +aggregation_params]
                                                                    ├── ac_preprocessing_config
                                                                    └── ac_preprocessing_parameters
                                                                                │
                                                                                └── ac_embeddings_preprocessed_train
                                                                                            │
                                                                                            ├── ac_temperature_correction_model
                                                                                            │           │
                                                                                            │           └── ac_embeddings_temperature_corrected_train
                                                                                            │                       │
    ac_outlier_detection_model ◄──────── ac_embeddings_normalized_train                     └───────────────────────┴── ac_model
```

______________________________________________________________________

## Required Op Updates

### 1. New Op: `fit_aggregation_parameters_op`

**Location**: `flowanalyzer/autocalibration/ops/training.py`

```python
from flowanalyzer.autocalibration.ops.aggregation import AggregationParams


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
        normalized_embeddings: List of normalized embeddings to fit parameters on.
        config: Aggregation configuration settings.

    Returns:
        Fitted AggregationParams instance with histogram bins and ranges.

    Raises:
        ValueError: If no embeddings provided.
    """
    if not normalized_embeddings:
        raise ValueError("No normalized embeddings provided for aggregation parameter fitting.")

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

    context.log.info(
        f"Fitted aggregation parameters on {len(normalized_embeddings)} embeddings. "
        f"Aligned timestamps: {aligned_timestamps}, Combine to liquid: {config.combine_to_liquid}"
    )
    return aggregation_parameters
```

### 2. Update `filter_embedding_references_op`

**Current implementation** (lines 174-204 in `ops/training.py`):

```python
@op(required_resource_keys={"output_storage"})
def filter_embedding_references_op(
    context: OpExecutionContext,
    embedding_references: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    if not config.apply_preprocessing:  # OLD - this parameter no longer exists
        context.log.info("Reference prefiltering disabled...")
        return embedding_references
    # Uses old mad_threshold parameter
```

**Required update**:

```python
@op(required_resource_keys={"output_storage"})
def filter_embedding_references_op(
    context: OpExecutionContext,
    embedding_references: dict[str, list[FlowData]],
    config: ReferencePreprocessingConfig,
) -> dict[str, list[FlowData]]:
    """Filter reference data by removing outliers and applying moving average.

    Args:
        context: Dagster op execution context.
        embedding_references: Dictionary of reference FlowData lists by phase.
        config: Configuration for reference preprocessing.

    Returns:
        Dictionary of filtered FlowData lists by phase.
    """
    context.log.info("Applying prefiltering to reference data.")
    filtered_references = {}
    for phase, flowdata_list in embedding_references.items():
        filtered_references[phase] = filter_reference(
            flowdata_list=flowdata_list,
            apply_outlier_removal=config.apply_outlier_removal,
            max_time_diff=config.max_time_diff,
            mad_outlier_threshold=config.mad_outlier_threshold,
            apply_moving_average=config.apply_moving_average,
            filter_window_duration=config.filter_window_duration,
            logger=context.log,
        )

    context.log.info(
        f"Filtered reference data: {sum(len(v) for v in filtered_references.values())} points remaining."
    )
    return filtered_references
```

### 3. Update `aggregate_embeddings_with_references_op`

**Current implementation** (lines 344-411 in `ops/training.py`):

```python
@op(...)
@with_mlflow_config_saving
def aggregate_embeddings_with_references_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    filtered_references: dict[str, list[FlowData]],
    config: AggregationConfig,  # OLD - uses config directly
):
    # Determines aligned_timestamps internally
    # Calls aggregate_embeddings_to_reference() function
    # Returns (embeddings, references, used_config)
```

**Required update**:

```python
@op(
    required_resource_keys={"mlflow_resource"},
    out={
        "aggregated_embeddings": Out(),
        "aggregated_references": Out(),
    },
)
def aggregate_embeddings_with_references_op(
    context: OpExecutionContext,
    normalized_embeddings: list[Embedding],
    filtered_references: dict[str, list[FlowData]],
    aggregation_parameters: AggregationParams,
) -> tuple[dict[str, list[Embedding]], dict[str, list[FlowData]]]:
    """Aggregate embeddings with references using pre-fitted parameters.

    Args:
        context: Dagster op execution context.
        normalized_embeddings: List of normalized embeddings.
        filtered_references: Dictionary of filtered references by phase.
        aggregation_parameters: Pre-fitted aggregation parameters.

    Returns:
        Tuple of (aggregated embeddings dict, aggregated references dict).

    Raises:
        ValueError: If inputs are empty.
    """
    if not normalized_embeddings:
        raise ValueError("No embeddings provided for aggregation.")
    if not filtered_references:
        raise ValueError("No reference data provided for aggregation.")

    context.log.info(
        f"Aggregating {len(normalized_embeddings)} embeddings and "
        f"{sum(len(v) for v in filtered_references.values())} reference data items."
    )

    embeddings_aggregated, references_aggregated = aggregation_parameters.apply_to_embeddings(
        data=normalized_embeddings,
        reference_flowdata=filtered_references,
        logger=context.log,
    )

    context.log.info(
        f"Aggregated embeddings into {sum(len(v) for v in embeddings_aggregated.values())} items."
    )
    return embeddings_aggregated, references_aggregated
```

**Note**: The output changes from 3 values to 2 - the `aggregation_config` output is no longer
needed since we now use pre-fitted `AggregationParams`.

### 4. Update `fit_preprocessing_op`

**Current implementation** (lines 414-476 in `ops/training.py`):

```python
@op(...)
def fit_preprocessing_op(
    context: OpExecutionContext,
    aggregated_embeddings: dict[str, list[Embedding]],
    aggregated_references: dict[str, list[FlowData]],
    config: AcPreprocessingConfig,
):
    # Missing aggregation_parameters and embedding_model_dict
    # Missing log_feature_indices() call
```

**Required update**:

```python
from flowanalyzer.autocalibration.ops.logging import log_feature_indices
from flowanalyzer.utils.mlflowutils import get_measurement_names_from_embedding_model_run_id


@op(
    required_resource_keys={"output_storage", "mlflow_resource"},
    out={
        "preprocessing_config": Out(),
        "preprocessing_parameters": Out(),
    },
)
@with_mlflow_parameter_saving
@with_mlflow_config_saving
def fit_preprocessing_op(
    context: OpExecutionContext,
    aggregated_embeddings: dict[str, list[Embedding]],
    aggregated_references: dict[str, list[FlowData]],
    aggregation_parameters: AggregationParams,
    embedding_model_dict: dict,
    config: AcPreprocessingConfig,
):
    """Fit preprocessing parameters for embeddings.

    Args:
        context: Dagster op execution context.
        aggregated_embeddings: Dictionary of aggregated embeddings by phase.
        aggregated_references: Dictionary of aggregated references by phase.
        aggregation_parameters: Fitted aggregation parameters (for logging).
        embedding_model_dict: Embedding model configuration dictionary.
        config: Configuration for preprocessing.

    Returns:
        Tuple of (used config, preprocessing parameters object or None).

    Raises:
        ValueError: If aggregated data is empty.
    """
    if not aggregated_embeddings:
        raise ValueError("No aggregated embeddings provided for preprocessing.")

    if not config.apply_preprocessing:
        context.log.info("Preprocessing disabled. Returning default configuration.")
        used_config = AcPreprocessingConfig(
            apply_preprocessing=False,
            number_of_selected_features=config.number_of_selected_features,
            add_gramschmidt_orthogonalization=config.add_gramschmidt_orthogonalization,
        )
        return used_config, None

    context.log.info("Fitting preprocessing parameters.")
    if config.add_gramschmidt_orthogonalization:
        context.log.info("Using Gram-Schmidt orthogonalization for preprocessing.")
        preprocessing_parameters = GramSchmidtPreprocessing()
    else:
        context.log.info("Using CrossCorr preprocessing for preprocessing.")
        preprocessing_parameters = CrossCorrPreprocessing()

    preprocessing_parameters.fit(
        data=aggregated_embeddings,
        flow_references=aggregated_references,
        number_of_selected_features=config.number_of_selected_features,
        logger=context.log,
    )

    # Log feature indices to MLflow
    measurement_names = get_measurement_names_from_embedding_model_run_id(
        embedding_model_run_id=embedding_model_dict["run_id"]
    )
    example_phase = next(iter(aggregated_embeddings.keys()))
    log_feature_indices(
        embedding=aggregated_embeddings[example_phase][0],
        aggregation_parameters=aggregation_parameters,
        measurement_names=measurement_names,
        feature_indices=preprocessing_parameters.feature_indices,
        correlation_factors=preprocessing_parameters.correlation_factors,
    )

    used_config = AcPreprocessingConfig(
        apply_preprocessing=config.apply_preprocessing,
        number_of_selected_features=config.number_of_selected_features,
        add_gramschmidt_orthogonalization=config.add_gramschmidt_orthogonalization,
    )

    return used_config, preprocessing_parameters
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
    # Stage 1: Data Loading
    embedding_files = collect_embedding_files_op()
    embeddings_loaded, embedding_model_dict = load_embeddings_op(embedding_files=embedding_files)
    embedding_references = load_embedding_references_op(embedding_files=embedding_files)

    # Stage 2: Reference Filtering (UPDATED)
    filtered_references = filter_embedding_references_op(embedding_references=embedding_references)

    # Stage 3: Embedding Normalization
    embedding_normalization_params = fit_embedding_normalization_op(
        embeddings_loaded=embeddings_loaded
    )
    normalized_embeddings = normalize_embeddings_op(
        embeddings=embeddings_loaded,
        embedding_normalization_params=embedding_normalization_params,
    )

    # Stage 4: Aggregation Parameters (NEW)
    aggregation_parameters = fit_aggregation_parameters_op(
        normalized_embeddings=normalized_embeddings,
    )

    # Stage 5: Aggregation (UPDATED - now uses fitted parameters)
    aggregated_embeddings, aggregated_references = aggregate_embeddings_with_references_op(
        normalized_embeddings=normalized_embeddings,
        filtered_references=filtered_references,
        aggregation_parameters=aggregation_parameters,
    )

    # Stage 6: Preprocessing (UPDATED - now receives aggregation_parameters)
    _, preprocessing_parameters = fit_preprocessing_op(
        aggregated_embeddings=aggregated_embeddings,
        aggregated_references=aggregated_references,
        aggregation_parameters=aggregation_parameters,
        embedding_model_dict=embedding_model_dict,
    )

    preprocessed_embeddings = apply_preprocessing_op(
        aggregated_embeddings=aggregated_embeddings,
        preprocessing_parameters=preprocessing_parameters,
    )

    # Stage 7: Flow Normalization
    flow_normalization_params = fit_flow_normalization_op(flow_references=aggregated_references)
    aggregated_normalized_references = normalize_references_op(
        flow_references=aggregated_references,
        flow_normalization_parameters=flow_normalization_params,
    )

    # Stage 8: Temperature Correction
    temperature_correction_model = fit_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings
    )
    temperature_corrected_embeddings = apply_temperature_correction_op(
        preprocessed_embeddings=preprocessed_embeddings,
        temperature_correction_model=temperature_correction_model,
    )

    # Stage 9: Outlier Detection
    fit_outlier_detection_op(normalized_embeddings=normalized_embeddings)

    # Stage 10: Model Training
    train_autocalibration_model_op(
        temperature_corrected_embeddings=temperature_corrected_embeddings,
        normalized_references=aggregated_normalized_references,
        embedding_model_dict=embedding_model_dict,
    )
```

______________________________________________________________________

## Required Imports Update

Add to `ops/training.py`:

```python
from flowanalyzer.autocalibration.ops.aggregation import AggregationParams
from flowanalyzer.autocalibration.ops.logging import log_feature_indices
from flowanalyzer.utils.mlflowutils import get_measurement_names_from_embedding_model_run_id
```

Remove from `ops/training.py`:

```python
from flowanalyzer.autocalibration.ops.aggregation import aggregate_embeddings_to_reference
```

Update in `jobs.py`:

```python
from flowanalyzer.autocalibration.ops.training import (
    aggregate_embeddings_with_references_op,
    apply_preprocessing_op,
    apply_temperature_correction_op,
    filter_embedding_references_op,
    fit_aggregation_parameters_op,  # ADD THIS
    fit_embedding_normalization_op,
    fit_flow_normalization_op,
    fit_outlier_detection_op,
    fit_preprocessing_op,
    fit_temperature_correction_op,
    load_embedding_references_op,
    normalize_embeddings_op,
    normalize_references_op,
    train_autocalibration_model_op,
)
```

______________________________________________________________________

## Implementation Checklist

### Ops Updates (`flowanalyzer/autocalibration/ops/training.py`)

- [ ] Add import for `AggregationParams` from `ops/aggregation.py`
- [ ] Add import for `log_feature_indices` from `ops/logging.py`
- [ ] Add import for `get_measurement_names_from_embedding_model_run_id` from `utils/mlflowutils.py`
- [ ] Remove import for `aggregate_embeddings_to_reference`
- [ ] Create `fit_aggregation_parameters_op` (new op)
- [ ] Update `filter_embedding_references_op`:
  - [ ] Remove `apply_preprocessing` check
  - [ ] Update `filter_reference()` call with new parameters
- [ ] Update `aggregate_embeddings_with_references_op`:
  - [ ] Change input from `config: AggregationConfig` to `aggregation_parameters: AggregationParams`
  - [ ] Replace function call with `aggregation_parameters.apply_to_embeddings()`
  - [ ] Remove `aggregation_config` output (now 2 outputs instead of 3)
  - [ ] Remove `@with_mlflow_config_saving` decorator (no longer saving config here)
- [ ] Update `fit_preprocessing_op`:
  - [ ] Add `aggregation_parameters: AggregationParams` parameter
  - [ ] Add `embedding_model_dict: dict` parameter
  - [ ] Add `log_feature_indices()` call

### Job Updates (`flowanalyzer/autocalibration/jobs.py`)

- [ ] Add import for `fit_aggregation_parameters_op`
- [ ] Add `fit_aggregation_parameters_op()` call after normalization
- [ ] Update `aggregate_embeddings_with_references_op()` call:
  - [ ] Pass `aggregation_parameters` instead of using config
  - [ ] Change unpacking from 3 values to 2 values
- [ ] Update `fit_preprocessing_op()` call:
  - [ ] Add `aggregation_parameters` argument
  - [ ] Add `embedding_model_dict` argument

### Unit Tests (`tests/unit/autocalibration/ops/test_training.py`)

- [ ] Test `fit_aggregation_parameters_op`:
  - [ ] Test with valid normalized embeddings
  - [ ] Test `one_model_for_all` logic
  - [ ] Test `combine_to_liquid` timestamp alignment
  - [ ] Test empty embeddings raises ValueError

______________________________________________________________________

## Notes

### Breaking Changes

1. **`aggregate_embeddings_with_references_op` output signature changed**:

   - Old: `(aggregated_embeddings, aggregated_references, aggregation_config)`
   - New: `(aggregated_embeddings, aggregated_references)`
   - Any code unpacking 3 values will break

1. **`fit_preprocessing_op` input signature changed**:

   - Added required `aggregation_parameters` and `embedding_model_dict` parameters

### Migration Path

Since the ops and jobs are being updated together in Phase 5, there's no backward
compatibility concern. However, ensure all tests are updated before committing.

### Shared Op Considerations

The `fit_aggregation_parameters_op` is created in Phase 5 and the fitted `AggregationParams`
must be saved to storage for use in:

- Phase 6 (`job_autocalibration_inference_ops`): Loaded from MLflow run for inference aggregation
- Phase 7 (`job_autocalibration_test_ops`): Loaded from MLflow run for test aggregation

______________________________________________________________________

## Commit Message

```
feat(autocalibration): add aggregation parameters fitting to training ops

- Add fit_aggregation_parameters_op to fit AggregationParams
- Update filter_embedding_references_op with new filter_reference() signature
- Update aggregate_embeddings_with_references_op to use AggregationParams
- Update fit_preprocessing_op to log feature indices with aggregation params
- Update job_autocalibration_train_ops pipeline flow

This aligns the op-based training job with asset changes from main merge,
enabling consistent aggregation parameters between training and inference.
```
