"""Ops for exporting the encoder from fingerprint models to ONNX format, benchmarking, and
validation."""

from pathlib import Path

import numpy as np
import torch

from dagster import OpExecutionContext, op
from flowanalyzer.benchmarking.torchonnxarena.torchonnxarenarun import TorchOnnxArenaRun
from flowanalyzer.export.configs import EmbeddingValidationConfig, TorchOnnxArenaConfig
from flowanalyzer.export.core.pytorchexport import PytorchToOnnxExporter
from flowanalyzer.export.utils import plot_differences_histogram, plot_embedding_equality_matrix
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.storeutils import store_in_json
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck


@op(required_resource_keys={"export_storage"})
def export_encoder_to_onnx_op(
    context: OpExecutionContext,
    export_dir: Path,
    fp_model: BaseAutoEncoder,
    bscans_transformed: list[torch.Tensor],
) -> Path:
    """Export the encoder to ONNX format.

    Args:
        context: Dagster op execution context providing resources and logging.
        export_dir: Path to the ONNX export directory.
        fp_model: The fingerprint model containing the encoder.
        bscans_transformed: List of transformed B-scan tensors for test input.

    Returns:
        Path to the exported ONNX encoder file.
    """
    export_storage = context.resources.export_storage

    context.log.info(f"Exporting encoder of fingerprint model in ONNX format to: {export_dir}")

    exporter = PytorchToOnnxExporter()

    encoder_export_path = exporter.export_to_storage(
        model=fp_model.encoder,
        test_input=bscans_transformed[0],
        data_storage=export_storage,
        export_path=export_dir / Filenames.onnx_encoder,
        logger=context.log,
    )

    context.log.info(f"Encoder exported to ONNX format at: {encoder_export_path}")
    return encoder_export_path


@op(required_resource_keys={"export_storage"})
def benchmark_encoder_op(
    context: OpExecutionContext,
    encoder_path: Path,
    fp_model: BaseAutoEncoder,
    bscans_transformed: list[torch.Tensor],
    config: TorchOnnxArenaConfig,
) -> None:
    """Benchmark the exported ONNX encoder model against PyTorch.

    Args:
        context: Dagster op execution context providing resources and logging.
        encoder_path: Path to the exported ONNX encoder.
        fp_model: The fingerprint model containing the PyTorch encoder.
        bscans_transformed: List of transformed B-scan tensors for benchmarking.
        config: Benchmarking configuration.
    """
    export_storage = context.resources.export_storage
    torchonnx_benchmarker = TorchOnnxArenaRun(config)

    context.log.info(f"[Benchmarking]: Performance benchmark encoder model at: {encoder_path}")
    benchmark_path = Path(
        encoder_path.parent, Dirnames.torch_onnx_benchmark, Dirnames.encoder_benchmark
    )

    torchonnx_benchmarker.benchmark_and_compare_models(
        pytorch_model=fp_model.encoder,
        onnx_path=encoder_path,
        test_input=bscans_transformed[0],
        output_storage=export_storage,
        subfolder=benchmark_path,
        logger=context.log,
    )

    context.log.info(f"[Benchmarking]: Encoder benchmarking report saved at: {benchmark_path}")
    for recommendation in torchonnx_benchmarker.recommendations:
        context.log.info(f"[Benchmarking]: Encoder recommendation: {recommendation}")


@op(required_resource_keys={"export_storage"})
def compute_onnx_embeddings_op(
    context: OpExecutionContext,
    encoder_path: Path,
    bscans_transformed: list[torch.Tensor],
) -> np.ndarray:
    """Calculate embeddings using the exported ONNX encoder.

    Args:
        context: Dagster op execution context providing resources and logging.
        encoder_path: Path to the exported ONNX encoder.
        bscans_transformed: List of transformed B-scan tensors.

    Returns:
        NumPy array of ONNX embeddings.
    """
    export_storage = context.resources.export_storage

    context.log.info(f"Calculating embeddings using ONNX model at: {encoder_path}")

    ort_session, input_names = load_onnx_session(storage=export_storage, path=encoder_path)

    embeddings = []
    for i, bscan_tensor in enumerate(bscans_transformed):
        if i % 25 == 0:
            context.log.info(f"Processing BScan {i + 1}/{len(bscans_transformed)}")

        inputs = {input_names[0]: bscan_tensor}
        outputs = run_onnx_inference(session=ort_session, inputs=inputs)
        embeddings.append(outputs[0])

    embeddings = np.squeeze(np.array(embeddings))

    context.log.info(
        f"Successfully generated {embeddings.shape[0]} ONNX embeddings (shape: {embeddings.shape})"
    )

    return embeddings


@op(required_resource_keys={"export_storage"})
def validate_embeddings_op(
    context: OpExecutionContext,
    encoder_path: Path,
    torch_embeddings: list[torch.Tensor],
    onnx_embeddings: np.ndarray,
    config: EmbeddingValidationConfig,
) -> None:
    """Validate ONNX embeddings against PyTorch embeddings.

    Compares embeddings using ArrayEqualityCheck and generates validation reports
    and visualizations.

    Args:
        context: Dagster op execution context providing resources and logging.
        encoder_path: Path to the ONNX encoder (for determining output path).
        torch_embeddings: List of PyTorch embedding tensors.
        onnx_embeddings: NumPy array of ONNX embeddings.
        config: Validation configuration with absolute_tolerance.
    """
    export_storage = context.resources.export_storage
    validation_path = Path(encoder_path.parent, Dirnames.onnx_embedding_validation)

    context.log.info("[Embedding Validation]: Validating embeddings (ONNX vs PyTorch)")

    torch_embeddings_np = np.array(
        [emb.detach().cpu().numpy().squeeze() for emb in torch_embeddings]
    ).squeeze()

    equality_checker = ArrayEqualityCheck(
        original_array=torch_embeddings_np,
        target_array=onnx_embeddings,
        absolute_tolerance=config.absolute_tolerance,
    )

    if not equality_checker.equal:
        context.log.warning(
            f"[Embedding Validation]: ONNX and PyTorch embeddings mismatch "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )
        for key, value in equality_checker.report.items():
            context.log.warning(f"[Embedding Validation]: Report --- {key}: {value}")
    else:
        context.log.info(
            f"[Embedding Validation]: ONNX and PyTorch embeddings match "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )

    report_path = Path(validation_path, Filenames.onnx_validation_report)
    store_in_json(
        output_storage=export_storage,
        file_path=report_path,
        data=equality_checker.report,
    )
    context.log.info(f"[Embedding Validation]: Stored validation report at {report_path}.")

    plot_path = Path(validation_path, Filenames.onnx_embedding_equality_matrix)
    plot_embedding_equality_matrix(
        equality_checker=equality_checker,
        torch_embeddings=torch_embeddings_np,
        output_storage=export_storage,
        file_path=plot_path,
        show=False,
    )
    context.log.info(f"[Embedding Validation]: Stored equality matrix at {plot_path}.")

    plot_path = Path(validation_path, Filenames.onnx_embedding_differences_histogram)
    plot_differences_histogram(
        equality_checker=equality_checker,
        output_storage=export_storage,
        file_path=plot_path,
        bins=50,
        show=False,
    )
    context.log.info(f"[Embedding Validation]: Stored difference histogram at {plot_path}.")
