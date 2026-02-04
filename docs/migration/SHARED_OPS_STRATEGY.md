# Shared Ops Strategy

This document identifies common ops that will be reused across multiple phases and recommends where to implement them to avoid duplication.

______________________________________________________________________

## Shared Ops Analysis

### 1. `collect_sensor_files_op`

**Used in phases**: 1, 3, 4, 11, 12, 13, 15 (7 phases)

**Recommendation**: Create in **Phase 1** in a shared location.

**Location**: `flowanalyzer/data/ops/common_ops.py`

**Rationale**:

- Most frequently reused op across the entire migration
- Core functionality for 7 out of 15 phases
- `flowanalyzer/data/` is already the home of sensor file logic
- Can be imported by all other phases

**Signature**:

```python
@op(required_resource_keys={"emat_input_storage"})
def collect_sensor_files_op(
    context: OpExecutionContext,
    config: EmatSensorFilesConfig,
) -> list[EmatSensorDataFile]:
    """
    Collect EMAT sensor files from storage based on time range and filters.

    Reusable op for multiple workflows requiring sensor file input.
    """
    emat_input_storage: DataStorage = context.resources.emat_input_storage

    emat_sensor_files = collect_sensor_files(
        data_storage=emat_input_storage,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=context.log,
    )

    context.log.info(f"Collected {len(emat_sensor_files)} sensor files")
    return emat_sensor_files
```

______________________________________________________________________

### 2. `load_sensor_configuration_op`

**Used in phases**: 4, 6, 12 (3 sensor-triggered phases)

**Recommendation**: Create in **Phase 4** in automation module.

**Location**: `flowanalyzer/automation/ops/sensor_ops.py`

**Rationale**:

- Only used by sensor-triggered jobs
- Belongs with sensor/automation logic
- Can be imported by phases 6 and 12

**Signature**:

```python
@op(required_resource_keys={"set_configuration", "configuration_storage"})
def load_sensor_configuration_op(
    context: OpExecutionContext,
) -> dict[str, str] | None:
    """
    Load sensor configuration for automated job runs.

    Returns empty dict if set_configuration is True (config run mode).
    """
    if context.resources.set_configuration:
        context.log.info("Running in configuration mode - skipping config load")
        return {}

    # Load actual configuration if needed
    return None
```

______________________________________________________________________

### 3. Model Loading Ops

**Phases with model loading**:

- Phase 3: Fingerprint fitting (creates model)
- Phase 4: Fingerprint inference (`load_fingerprint_model_op`)
- Phase 5: Autocalibration training (creates models)
- Phase 6: Autocalibration inference (`load_autocalibration_models_op`)
- Phase 7: Autocalibration test (`load_autocalibration_models_op`)
- Phase 11: Emlichheim fitting (creates model)
- Phase 12: Emlichheim inference (`load_noise_cleaning_model_op`)

**Recommendation**: **NOT shared** - each workflow has different model types

**Rationale**:

- Fingerprint, autocalibration, and emlichheim models are fundamentally different
- Loading logic is workflow-specific
- Keep in respective workflow ops directories
- Phase 6 and 7 CAN share `load_autocalibration_models_op` since both are autocalibration

______________________________________________________________________

### 4. Autocalibration Inference Ops

**Phase 6** (autocalibration inference) defines:

- `collect_embedding_files_op`
- `load_embeddings_op`
- `load_autocalibration_models_op`
- `normalize_embeddings_op`
- `detect_outliers_op`
- `preprocess_embeddings_op`
- `correct_temperature_op`
- `estimate_flows_op`

**Phase 7** (autocalibration test) reuses most from Phase 6, adds:

- `evaluate_autocalibration_op`
- `aggregate_flowdata_with_reference_op`

**Recommendation**: Create in **Phase 6**, import in **Phase 7**

**Location**: `flowanalyzer/autocalibration/ops/inference.py`

**Rationale**:

- Phase 7 explicitly stated it reuses ops from Phase 6
- Both are autocalibration workflows
- Evaluation ops specific to Phase 7 can be added separately

______________________________________________________________________

### 5. Reference/Gaslift Processing Ops

**Phase 8** (preprocess reference): 7 ops for reference data\
**Phase 9** (preprocess gaslift): 3 ops for gaslift data

**Recommendation**: **NOT shared** - similar structure but different data

**Rationale**:

- Different data sources and processing logic
- Phases are independent
- Some structural similarity but not enough for sharing

______________________________________________________________________

## Implementation Order and Dependencies

### Phase 1 (Dataset Generation)

**Creates**:

- `flowanalyzer/data/ops/common_ops.py` with `collect_sensor_files_op`
- Sets the pattern for all other phases

**No dependencies**

______________________________________________________________________

### Phase 2 (Backbone Training)

**Creates**: Backbone-specific ops\
**Depends on**: None\
**Imports**: None

______________________________________________________________________

### Phase 3 (Fingerprint Fitting)

**Creates**: Fingerprint fitting ops\
**Depends on**: Phase 1 (sensor files collection)\
**Imports**: `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`

______________________________________________________________________

### Phase 4 (Fingerprint Inference) ⚠️ Sensor-triggered

**Creates**:

- `flowanalyzer/automation/ops/sensor_ops.py` with `load_sensor_configuration_op`
- Fingerprint inference ops

**Depends on**: Phase 1, Phase 3 (model from fitting)\
**Imports**: `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`

______________________________________________________________________

### Phase 5 (Autocalibration Training)

**Creates**: 15 autocalibration training ops\
**Depends on**: None\
**Imports**: None (uses embeddings, not raw sensor files)

______________________________________________________________________

### Phase 6 (Autocalibration Inference) ⚠️ Sensor-triggered

**Creates**: `flowanalyzer/autocalibration/ops/inference.py` with 8 inference ops\
**Depends on**: Phase 4 (sensor config op), Phase 5 (trained models)\
**Imports**: `load_sensor_configuration_op` from `flowanalyzer.automation.ops.sensor_ops`

______________________________________________________________________

### Phase 7 (Autocalibration Test)

**Creates**: 2 evaluation ops\
**Depends on**: Phase 6 (inference ops), Phase 5 (trained models)\
**Imports**: Most ops from `flowanalyzer.autocalibration.ops.inference`

______________________________________________________________________

### Phase 8 (Preprocess Reference)

**Creates**: 7 reference preprocessing ops\
**Depends on**: None\
**Imports**: None

______________________________________________________________________

### Phase 9 (Preprocess Gaslift)

**Creates**: 3 gaslift preprocessing ops\
**Depends on**: None\
**Imports**: None

______________________________________________________________________

### Phase 10 (Pretrained Backbone)

**Creates**: 1 simple registration op\
**Depends on**: None\
**Imports**: None

______________________________________________________________________

### Phase 11 (Emlichheim Fitting)

**Creates**: Emlichheim fitting ops\
**Depends on**: Phase 1 (sensor files)\
**Imports**: `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`

______________________________________________________________________

### Phase 12 (Emlichheim Inference) ⚠️ Sensor-triggered

**Creates**: Emlichheim inference ops\
**Depends on**: Phase 1 (sensor files), Phase 4 (sensor config), Phase 11 (fitted model)\
**Imports**:

- `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- `load_sensor_configuration_op` from `flowanalyzer.automation.ops.sensor_ops`

______________________________________________________________________

### Phase 13 (Datahandler Emulation)

**Creates**: Datahandler ops\
**Depends on**: Phase 1 (sensor files)\
**Imports**: `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`

______________________________________________________________________

### Phase 14 (Flow Regime Estimation)

**Creates**: Flow regime ops\
**Depends on**: None (uses datahandler results)\
**Imports**: None

______________________________________________________________________

### Phase 15 (FP Model Export ONNX)

**Creates**: ONNX export ops\
**Depends on**: Phase 1 (sensor files), Phase 3/4 (fingerprint model)\
**Imports**: `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`

______________________________________________________________________

## Dependency Graph

```
Phase 1 (Dataset Gen) ─────┐
                            ├──> Phase 3 (FP Fitting) ───┐
                            │                             ├──> Phase 4 (FP Inference) ─┐
                            │                             │                             │
                            ├──> Phase 11 (Emlich Fit) ──┼──> Phase 12 (Emlich Infer)──┤
                            │                             │                             │
                            ├──> Phase 13 (Datahandler)  │                             │
                            │                             │                             │
                            └──> Phase 15 (ONNX Export)──┘                             │
                                                                                         │
Phase 4 (creates sensor_ops) ───────────────────────────────────────────────────────────┤
                                                                                         │
Phase 5 (AC Train) ────┐                                                                │
                       ├──> Phase 6 (AC Inference) ─────────────────────────────────────┤
                       │                            │                                    │
                       └────────────────────────────┴──> Phase 7 (AC Test)              │
                                                                                         │
Phase 2 (Backbone)  (independent)                                                       │
Phase 8 (Ref Prep)  (independent)                                                       │
Phase 9 (Gaslift)   (independent)                                                       │
Phase 10 (Backbone) (independent)                                                       │
Phase 14 (Flow Reg) (independent)                                                       │
                                                                                         │
All sensor-triggered jobs import from Phase 4 ←──────────────────────────────────────────┘
```

______________________________________________________________________

## Critical Path

The critical dependency path for sensor-triggered jobs:

1. **Phase 1** → Creates `collect_sensor_files_op`
1. **Phase 3** → Uses sensor files op
1. **Phase 4** → Creates `load_sensor_configuration_op` + uses sensor files op
1. **Phase 5** → Creates AC models (independent)
1. **Phase 6** → Uses sensor config op + AC models
1. **Phase 11** → Uses sensor files op
1. **Phase 12** → Uses sensor config op + sensor files op

**Recommendation**: Execute phases in the exact order specified to minimize rework.

______________________________________________________________________

## Summary of Shared Ops

| Op Name                        | Created In | Used In Phases          | Location                                        |
| ------------------------------ | ---------- | ----------------------- | ----------------------------------------------- |
| `collect_sensor_files_op`      | Phase 1    | 1, 3, 4, 11, 12, 13, 15 | `flowanalyzer/data/ops/common_ops.py`           |
| `load_sensor_configuration_op` | Phase 4    | 4, 6, 12                | `flowanalyzer/automation/ops/sensor_ops.py`     |
| AC inference ops (8 ops)       | Phase 6    | 6, 7                    | `flowanalyzer/autocalibration/ops/inference.py` |

**Total shared ops**: 10 ops across 3 locations\
**Total unique ops**: ~80+ ops across all 15 phases\
**Duplication savings**: ~15-20% reduction by sharing these ops

______________________________________________________________________

## Action Items for Implementation

1. **Phase 1**: Create `flowanalyzer/data/ops/common_ops.py` as new file
1. **Phase 1**: Implement `collect_sensor_files_op` in common_ops.py
1. **Phase 3+**: Import `collect_sensor_files_op` instead of reimplementing
1. **Phase 4**: Create `flowanalyzer/automation/ops/sensor_ops.py` as new file
1. **Phase 4**: Implement `load_sensor_configuration_op` in sensor_ops.py
1. **Phase 6**: Design inference ops for reuse in Phase 7
1. **Phase 6+**: Import sensor_ops when needed
1. **Phase 7**: Import inference ops from Phase 6
1. **Phase 12**: Import both common_ops and sensor_ops

______________________________________________________________________

## Updated Phase Files Needed

The following phase files should be updated to reference shared ops:

- ✅ Phase 1: Add note about creating common_ops.py
- ✅ Phase 3: Change to "import `collect_sensor_files_op`"
- ✅ Phase 4: Add creation of sensor_ops.py
- ✅ Phase 6: Note that ops will be reused in Phase 7
- ✅ Phase 7: Emphasize importing from Phase 6
- ✅ Phase 11: Change to "import `collect_sensor_files_op`"
- ✅ Phase 12: Import both shared ops
- ✅ Phase 13: Change to "import `collect_sensor_files_op`"
- ✅ Phase 15: Change to "import `collect_sensor_files_op`"
