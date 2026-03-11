"""Job definitions for fingerprint model ONNX export pipeline.

This module contains the op-based job definition for exporting fingerprint models
to ONNX format, including benchmarking and validation.
"""

from dagster import job
from flowanalyzer.data.ops.loading import collect_sensor_files_op
from flowanalyzer.export.ops.decoder import (
    benchmark_decoder_op,
    export_decoder_to_onnx_op,
    reconstruct_bscans_op,
    validate_reconstructed_bscans_op,
)
from flowanalyzer.export.ops.encoder import (
    benchmark_encoder_op,
    compute_onnx_embeddings_op,
    export_encoder_to_onnx_op,
    validate_embeddings_op,
)
from flowanalyzer.export.ops.preparation import (
    create_export_directory_op,
    extract_model_parameters_op,
    extract_model_routines_op,
    prepare_channeled_bscans_op,
    prepare_export_data_op,
)
from flowanalyzer.fingerprint.ops.model_ops import load_fingerprint_model_op
from flowanalyzer.utils.filenames import Jobnames


@job(
    name=Jobnames.fp_model_onnx_export,
    description="Job to export a registered fingerprint model to ONNX format. "
    "Includes benchmarking PyTorch vs ONNX and validation of exported models.",
)
def job_fp_model_export_onnx():
    """Export fingerprint model to ONNX format with benchmarking and validation.

    This job performs the complete ONNX export pipeline:
    1. Stage 1: Setup & data preparation
       - Load sensor files and fingerprint model
       - Create export directory
       - Extract model routines and parameters
       - Prepare channeled B-scans and export data

    2. Stage 2: ONNX export
       - Export encoder to ONNX format
       - Export decoder to ONNX format (optional, based on config)

    3. Stage 3: Benchmarking
       - Benchmark encoder (PyTorch vs ONNX)
       - Benchmark decoder (PyTorch vs ONNX, if exported)

    4. Stage 4: Validation
       - Compute ONNX embeddings
       - Validate embeddings against PyTorch
       - Reconstruct B-scans using ONNX decoder (if exported)
       - Validate reconstructed B-scans against PyTorch

    The encoder and decoder branches run in parallel where possible.
    Decoder operations are conditionally skipped based on ExportConfig.skip_decoder_export.
    """
    # Stage 1: Setup & Data Preparation
    sensor_files = collect_sensor_files_op()
    fp_model = load_fingerprint_model_op()

    export_dir = create_export_directory_op(fp_model=fp_model)
    model_routines = extract_model_routines_op(export_dir=export_dir, fp_model=fp_model)
    model_parameters = extract_model_parameters_op(export_dir=export_dir, fp_model=fp_model)

    bscans_channeled = prepare_channeled_bscans_op(
        sensor_files=sensor_files,
        fp_model=fp_model,
        model_routines=model_routines,
        model_parameters=model_parameters,
    )

    bscans_transformed, torch_embeddings, torch_reconstructed = prepare_export_data_op(
        fp_model=fp_model,
        bscans_channeled=bscans_channeled,
    )

    # Stage 2: ONNX Export (encoder and decoder can run in parallel)
    encoder_path = export_encoder_to_onnx_op(
        export_dir=export_dir,
        fp_model=fp_model,
        bscans_transformed=bscans_transformed,
    )

    decoder_path = export_decoder_to_onnx_op(
        export_dir=export_dir,
        fp_model=fp_model,
        torch_embeddings=torch_embeddings,
        torch_reconstructed_bscans=torch_reconstructed,
    )

    # Stage 3: Benchmarking (encoder and decoder benchmarks can run in parallel)
    benchmark_encoder_op(
        encoder_path=encoder_path,
        fp_model=fp_model,
        bscans_transformed=bscans_transformed,
    )

    benchmark_decoder_op(
        decoder_path=decoder_path,
        fp_model=fp_model,
        torch_embeddings=torch_embeddings,
    )

    # Stage 4: Validation
    # Encoder validation branch
    onnx_embeddings = compute_onnx_embeddings_op(
        encoder_path=encoder_path,
        bscans_transformed=bscans_transformed,
    )

    validate_embeddings_op(
        encoder_path=encoder_path,
        torch_embeddings=torch_embeddings,
        onnx_embeddings=onnx_embeddings,
    )

    # Decoder validation branch (runs in parallel with encoder validation)
    onnx_reconstructed = reconstruct_bscans_op(
        decoder_path=decoder_path,
        torch_embeddings=torch_embeddings,
    )

    validate_reconstructed_bscans_op(
        decoder_path=decoder_path,
        torch_reconstructed_bscans=torch_reconstructed,
        onnx_reconstructed_bscans=onnx_reconstructed,
    )
