# Phase 15: Fingerprint Model ONNX Export Job

**Job**: `job_fp_model_export_onnx` → `job_fp_model_export_onnx_ops`  
**Sensor Triggered**: No  
**Complexity**: High (13 assets)

---

## Current Assets

Located in `flowanalyzer/export/`:

1. `get_sensor_files` - Collect sensor files
2. `fp_model` - Load fingerprint model
3. `ox_export_dir` - Create export directory
4. `ox_model_parameters` - Extract model parameters
5. `ox_model_routines` - Extract preprocessing routines
6. `ox_bscans_channeled` - Prepare channeled BScans
7. `ox_prepare_export` - Prepare export metadata
8. `ox_encoder` - Export encoder to ONNX
9. `ox_decoder` - Export decoder to ONNX
10. `ox_encoder_benchmark` - Benchmark encoder
11. `ox_decoder_benchmark` - Benchmark decoder
12. `ox_embeddings` - Compute embeddings
13. `ox_reconstructed_bscans` - Reconstruct BScans
14. `ox_embeddings_validation` - Validate ONNX vs PyTorch

---

## Target Structure

### New Files

**Ops**: `flowanalyzer/export/ops/job_ops.py`

---

## Op Definitions

### Stage 1: Setup & Preparation
- `collect_sensor_files_op`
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

---

## Implementation Checklist

- [ ] Create `export/ops/job_ops.py`
- [ ] Implement 14 ops (reuse from `export/ops/pytorchexport.py`)
- [ ] Define `job_fp_model_export_onnx_ops`
- [ ] Create `FPModelExportOnnxOpConfig`
- [ ] Add job to `get_job_list()`
- [ ] Write tests (focus on integration)
- [ ] Run pre-commit
- [ ] Commit: `feat(export): migrate FP model ONNX export to op job`

---

## Notes

- **Final migration phase**
- Most complex export pipeline
- Heavy use of existing ONNX export utilities
- Validates ONNX model accuracy vs PyTorch
- Used for deploying models to edge devices
