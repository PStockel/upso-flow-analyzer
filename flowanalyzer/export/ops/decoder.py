"""Ops for exporting the decoder from fingerprint models to ONNX format, benchmarking,
and validation.
"""

from pathlib import Path

import numpy as np
import torch

from dagster import OpExecutionContext, op
from flowanalyzer.benchmarking.torchonnxarena.torchonnxarenarun import TorchOnnxArenaRun
from flowanalyzer.export.configs import (
    EmbeddingValidationConfig,
    ExportConfig,
    TorchOnnxArenaConfig,
)
from flowanalyzer.export.core.pytorchexport import PytorchToOnnxExporter
from flowanalyzer.export.utils import plot_differences_histogram
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.storeutils import store_in_json
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck


@op(required_resource_keys={"export_storage"})
def export_decoder_to_onnx_op(
    context: OpExecutionContext,
    export_dir: Path,
    fp_model: BaseAutoEncoder,
    torch_embeddings: list[torch.Tensor],
    torch_reconstructed_bscans: list[torch.Tensor] | None,
    config: ExportConfig,
) -> Path | None:
    """Export the decoder to ONNX format.

    Skips export if skip_decoder_export=True or no reconstructed B-scans available.

    Args:
        context: Dagster op execution context providing resources and logging.
        export_dir: Path to the ONNX export directory.
        fp_model: The fingerprint model containing the decoder.
        torch_embeddings: List of PyTorch embedding tensors for test input.
        torch_reconstructed_bscans: List of reconstructed B-scans (None if decoder skipped).
        config: Export configuration with skip_decoder_export flag.

    Returns:
        Path to the exported ONNX decoder file, or None if skipped.
    """
    if config.skip_decoder_export or torch_reconstructed_bscans is None:
        context.log.info("Decoder export skipped per configuration")
        return None

    export_storage = context.resources.export_storage

    context.log.info(f"Exporting decoder of fingerprint model in ONNX format to: {export_dir}")

    exporter = PytorchToOnnxExporter()

    decoder_export_path = exporter.export_to_storage(
        model=fp_model.decoder,
        test_input=torch_embeddings[0],
        data_storage=export_storage,
        export_path=export_dir / Filenames.onnx_decoder,
        logger=context.log,
    )

    context.log.info(f"Decoder exported to ONNX format at: {decoder_export_path}")
    return decoder_export_path


@op(required_resource_keys={"export_storage"})
def benchmark_decoder_op(
    context: OpExecutionContext,
    decoder_path: Path | None,
    fp_model: BaseAutoEncoder,
    torch_embeddings: list[torch.Tensor],
    config: TorchOnnxArenaConfig,
) -> None:
    """Benchmark the exported ONNX decoder model against PyTorch.

    Skips benchmarking if decoder_path is None.

    Args:
        context: Dagster op execution context providing resources and logging.
        decoder_path: Path to the exported ONNX decoder, or None if not exported.
        fp_model: The fingerprint model containing the PyTorch decoder.
        torch_embeddings: List of embedding tensors for benchmarking.
        config: Benchmarking configuration.
    """
    if decoder_path is None:
        context.log.warning("No decoder available - skipped benchmarking of ONNX decoder.")
        return

    export_storage = context.resources.export_storage
    torchonnx_benchmarker = TorchOnnxArenaRun(config)

    benchmark_path = Path(
        decoder_path.parent, Dirnames.torch_onnx_benchmark, Dirnames.decoder_benchmark
    )

    context.log.info(f"[Benchmarking]: Performance benchmark decoder model at: {decoder_path}")
    torchonnx_benchmarker.benchmark_and_compare_models(
        pytorch_model=fp_model.decoder,
        onnx_path=decoder_path,
        test_input=torch_embeddings[0],
        output_storage=export_storage,
        subfolder=benchmark_path,
        logger=context.log,
    )

    context.log.info(f"[Benchmarking]: Decoder benchmarking report saved at: {benchmark_path}")
    for recommendation in torchonnx_benchmarker.recommendations:
        context.log.info(f"[Benchmarking]: Decoder recommendation: {recommendation}")


@op(required_resource_keys={"export_storage"})
def reconstruct_bscans_op(
    context: OpExecutionContext,
    decoder_path: Path | None,
    torch_embeddings: list[torch.Tensor],
) -> np.ndarray | None:
    """Reconstruct B-scans using the exported ONNX decoder.

    Skips reconstruction if decoder_path is None.

    Args:
        context: Dagster op execution context providing resources and logging.
        decoder_path: Path to the exported ONNX decoder, or None if not exported.
        torch_embeddings: List of embedding tensors to decode.

    Returns:
        NumPy array of reconstructed B-scans, or None if decoder not available.
    """
    if decoder_path is None:
        context.log.info("No decoder available - skipping B-scan reconstruction.")
        return None

    export_storage = context.resources.export_storage

    context.log.info(f"Reconstructing B-scans using ONNX decoder model at: {decoder_path}")

    ort_session, input_names = load_onnx_session(storage=export_storage, path=decoder_path)

    reconstructed_bscans = []
    for i, embedding in enumerate(torch_embeddings):
        if i % 25 == 0:
            context.log.info(f"Processing embedding {i + 1}/{len(torch_embeddings)}")

        inputs = {input_names[0]: embedding}
        outputs = run_onnx_inference(session=ort_session, inputs=inputs)
        reconstructed_bscans.append(outputs[0])

    reconstructed_bscans = np.squeeze(np.array(reconstructed_bscans))

    context.log.info(
        f"Successfully generated {reconstructed_bscans.shape[0]} "
        f"ONNX reconstructed B-scans (shape: {reconstructed_bscans.shape})"
    )

    return reconstructed_bscans


@op(required_resource_keys={"export_storage"})
def validate_reconstructed_bscans_op(
    context: OpExecutionContext,
    decoder_path: Path | None,
    torch_reconstructed_bscans: list[torch.Tensor] | None,
    onnx_reconstructed_bscans: np.ndarray | None,
    config: EmbeddingValidationConfig,
) -> None:
    """Validate ONNX reconstructed B-scans against PyTorch reconstructions.

    Skips validation if any input is None.

    Args:
        context: Dagster op execution context providing resources and logging.
        decoder_path: Path to the ONNX decoder (for determining output path).
        torch_reconstructed_bscans: List of PyTorch reconstructed B-scan tensors.
        onnx_reconstructed_bscans: NumPy array of ONNX reconstructed B-scans.
        config: Validation configuration with absolute_tolerance.
    """
    if (
        decoder_path is None
        or torch_reconstructed_bscans is None
        or onnx_reconstructed_bscans is None
    ):
        context.log.info("Skipping reconstructed B-scan validation - decoder not exported.")
        return

    export_storage = context.resources.export_storage
    validation_path = Path(decoder_path.parent, Dirnames.onnx_reconstructed_bscan_validation)

    context.log.info("[Rec. Bscan Validation]: Validating BScan reconstructions (ONNX vs PyTorch)")

    torch_reconstructed_bscans_np = np.array(
        [bscan.detach().cpu().numpy().squeeze() for bscan in torch_reconstructed_bscans]
    ).squeeze()

    equality_checker = ArrayEqualityCheck(
        original_array=torch_reconstructed_bscans_np,
        target_array=onnx_reconstructed_bscans,
        absolute_tolerance=config.absolute_tolerance,
    )

    if not equality_checker.equal:
        context.log.warning(
            f"[Rec. Bscan Validation]: ONNX and PyTorch reconstructed B-scans mismatch "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )
        for key, value in equality_checker.report.items():
            context.log.warning(f"[Rec. Bscan Validation]: Report --- {key}: {value}")
    else:
        context.log.info(
            f"[Rec. Bscan Validation]: ONNX and PyTorch reconstructed B-scans match "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )

    report_path = Path(validation_path, Filenames.onnx_validation_report)
    store_in_json(
        output_storage=export_storage,
        file_path=report_path,
        data=equality_checker.report,
    )
    context.log.info(f"[Rec. Bscan Validation]: Stored validation report at {report_path}.")

    plot_path = Path(validation_path, Filenames.onnx_reconstructed_bscan_differences_histogram)
    plot_differences_histogram(
        equality_checker=equality_checker,
        output_storage=export_storage,
        file_path=plot_path,
        show=False,
    )
    context.log.info(f"[Rec. Bscan Validation]: Stored difference histogram at {plot_path}.")
