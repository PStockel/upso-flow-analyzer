# Phase 15: Fingerprint Model ONNX Export Job

**Job**: `job_fp_model_export_onnx` → `job_fp_model_export_onnx_ops`\
**Sensor Triggered**: No\
**Complexity**: High (13 assets)

______________________________________________________________________

## Current Assets

Located in `flowanalyzer/export/`:

1. `get_sensor_files` - Collect sensor files
1. `fp_model` - Load fingerprint model
1. `ox_export_dir` - Create export directory
1. `ox_model_parameters` - Extract model parameters
1. `ox_model_routines` - Extract preprocessing routines
1. `ox_bscans_channeled` - Prepare channeled BScans
1. `ox_prepare_export` - Prepare export metadata
1. `ox_encoder` - Export encoder to ONNX
1. `ox_decoder` - Export decoder to ONNX
1. `ox_encoder_benchmark` - Benchmark encoder
1. `ox_decoder_benchmark` - Benchmark decoder
1. `ox_embeddings` - Compute embeddings
1. `ox_reconstructed_bscans` - Reconstruct BScans
1. `ox_embeddings_validation` - Validate ONNX vs PyTorch

______________________________________________________________________

## Target Structure

### New Files

**Ops**: `flowanalyzer/export/ops/onnx_export.py`

**Jobs**: `flowanalyzer/export/jobs.py`

### Shared Ops (from Phase 1)

Import from `flowanalyzer/data/ops/common_ops.py`:

```python
from flowanalyzer.data.ops.common_ops import collect_sensor_files_op
```

______________________________________________________________________

## Op Definitions

### Stage 1: Setup & Preparation

- `collect_sensor_files_op` - **IMPORT** from `flowanalyzer.data.ops.common_ops`
- `load_fingerprint_model_op`
- `create_export_directory_op`
- `extract_model_parameters_op`
- `extract_model_routines_op`
- `prepare_channeled_bscans_op`
- `prepare_export_metadata_op`

### Stage 2: ONNX Export

- `export_encoder_to_onnx_op`
- `export_decoder_to_onnx_op`

### Stage 3: Benchmarking

- `benchmark_encoder_op`
- `benchmark_decoder_op`

### Stage 4: Validation

- `compute_embeddings_op`
- `reconstruct_bscans_op`
- `validate_onnx_embeddings_op`

______________________________________________________________________

## Implementation Checklist

- [ ] Create `flowanalyzer/export/ops/onnx_export.py`
- [ ] Import `collect_sensor_files_op` from `flowanalyzer.data.ops.common_ops`
- [ ] Implement 13 ops (reuse from `export/ops/pytorchexport.py`)
- [ ] Create `flowanalyzer/export/jobs.py`
- [ ] Define `job_fp_model_export_onnx_ops` in jobs.py
- [ ] Create `FPModelExportOnnxOpConfig`
- [ ] Add job to `get_job_list()` in `definitions.py`
- [ ] Write unit tests in `tests/unit/export/ops/test_onnx_export.py`
- [ ] Write integration test (focus on full pipeline)
- [ ] Run `uv run pre-commit run --all-files`
- [ ] Test in Dagster UI
- [ ] Commit: `feat(export): migrate FP model ONNX export to op job`

______________________________________________________________________

## Notes

- **Final migration phase**
- Most complex export pipeline
- Heavy use of existing ONNX export utilities
- Validates ONNX model accuracy vs PyTorch
- Used for deploying models to edge devices
- **Dependencies**: Requires Phase 1 completion (uses shared `collect_sensor_files_op`)
