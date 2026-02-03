"""
Assets for validating and exporting fingerprint model encoder to ONNX format
"""

from pathlib import Path

import numpy as np
import torch

from dagster import AssetExecutionContext, Output, asset
from flowanalyzer.benchmarking.torchonnxarena.torchonnxarenarun import TorchOnnxArenaRun
from flowanalyzer.export.configs import EmbeddingValidationConfig, TorchOnnxArenaConfig
from flowanalyzer.export.ops.pytorchexport import PytorchToOnnxExporter
from flowanalyzer.export.utils import plot_differences_histogram, plot_embedding_equality_matrix
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.storeutils import store_in_json
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck


@asset(
    required_resource_keys={"export_storage"},
    group_name="fp_model_onnx_export",
)
def ox_encoder(
    context: AssetExecutionContext,
    ox_export_dir: Path,
    fp_model: BaseAutoEncoder,
    ox_bscans_transformed: list[torch.Tensor],
):
    """Exports the encoder of the given fingerprint model to ONNX format and stores
    it in the deployment storage.
    """

    export_storage = context.resources.export_storage

    context.log.info(
        f"🚀 Exporting encoder of fingerprint model in ONNX format to: {ox_export_dir}"
    )

    exporter = PytorchToOnnxExporter()

    encoder_export_path = exporter.export_to_storage(
        model=fp_model.encoder,
        test_input=ox_bscans_transformed[0],
        data_storage=export_storage,
        export_path=ox_export_dir / Filenames.onnx_encoder,
        logger=context.log,
    )

    context.log.info(f"📦 Encoder exported to ONNX format at: {encoder_export_path}")
    return Output(encoder_export_path)


@asset(
    required_resource_keys={"export_storage"},
    group_name="fp_model_onnx_export",
)
def ox_encoder_benchmark(
    context: AssetExecutionContext,
    ox_encoder: Path,
    fp_model: BaseAutoEncoder,
    ox_bscans_transformed: list[torch.Tensor],
    config: TorchOnnxArenaConfig,
):
    """Benchmarks the exported ONNX encoder model in comparison to its
    torch pendant"""

    export_storage = context.resources.export_storage
    torchonnx_benchmarker = TorchOnnxArenaRun(config)

    context.log.info(f"[Benchmarking]: ⚡ Performance benchmark encoder model at: {ox_encoder}")
    benchmark_path = Path(
        *[ox_encoder.parent, Dirnames.torch_onnx_benchmark, Dirnames.encoder_benchmark]
    )

    torchonnx_benchmarker.benchmark_and_compare_models(
        pytorch_model=fp_model.encoder,
        onnx_path=ox_encoder,
        test_input=ox_bscans_transformed[0],
        output_storage=export_storage,
        subfolder=benchmark_path,
        logger=context.log,
    )

    context.log.info(f"[Benchmarking]: 🏁 Encoder benchmarking report saved at: {benchmark_path}")
    for recommendation in torchonnx_benchmarker.recommendations:
        context.log.info(f"[Benchmarking]: Encoder recommendation: {recommendation}")


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_embeddings(
    context: AssetExecutionContext,
    ox_encoder: Path,
    ox_bscans_transformed: list[torch.Tensor],
) -> np.ndarray:
    """Calculates embeddings using the exported ONNX model."""

    export_storage = context.resources.export_storage

    context.log.info(f"🛏️ Calculating embeddings using ONNX model at: {ox_encoder}")

    ort_session, input_names = load_onnx_session(storage=export_storage, path=ox_encoder)

    embeddings = []
    for i, bscan_tensor in enumerate(ox_bscans_transformed):
        if i % 25 == 0:
            context.log.info(f"📊 Processing BScan {i + 1}/{len(ox_bscans_transformed)}")

        inputs = {input_names[0]: bscan_tensor}
        outputs = run_onnx_inference(ort_session, inputs)
        embeddings.append(outputs[0])

    embeddings = np.squeeze(np.array(embeddings))

    context.log.info(
        f"✅ Successfully generated {embeddings.shape[0]} "
        f"ONNX embeddings (shape: {embeddings.shape})"
    )

    return embeddings


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_embeddings_validation(
    context: AssetExecutionContext,
    ox_encoder: Path,
    ox_torch_embeddings: list[torch.Tensor],
    ox_embeddings: np.ndarray,
    config: EmbeddingValidationConfig,
):
    """Validate the ONNX embeddings against the original torch model embeddings."""

    export_storage = context.resources.export_storage
    validation_path = Path(*[ox_encoder.parent, Dirnames.onnx_embedding_validation])

    context.log.info("[Embedding Validation]: 🔍 Validating embeddings (ONNX vs PyTorch)")

    torch_embeddings_np = np.array(
        [emb.detach().cpu().numpy().squeeze() for emb in ox_torch_embeddings]
    ).squeeze()

    equality_checker = ArrayEqualityCheck(
        original_array=torch_embeddings_np,
        target_array=ox_embeddings,
        absolute_tolerance=config.absolute_tolerance,
    )
    if not equality_checker.equal:
        context.log.warning(
            f"[Embedding Validation]: ⚠️ ONNX and PyTorch embeddings mismatch "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )
        for key, value in equality_checker.report.items():
            context.log.warning(f"[Embedding Validation]: Report --- {key}: {value}")
    else:
        context.log.info(
            f"[Embedding Validation]: ✅ ONNX and PyTorch embeddings match "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )

    report_path = Path(*[validation_path, Filenames.onnx_validation_report])
    store_in_json(
        output_storage=export_storage,
        file_path=report_path,
        data=equality_checker.report,
    )
    context.log.info(
        f"[Embedding Validation]: ✅ Stored embeddings validation report at {report_path}."
    )

    plot_path = Path(*[validation_path, Filenames.onnx_embedding_equality_matrix])

    plot_embedding_equality_matrix(
        equality_checker=equality_checker,
        torch_embeddings=torch_embeddings_np,
        output_storage=export_storage,
        file_path=plot_path,
        show=False,
    )

    context.log.info(
        f"[Embedding Validation]: ✅ Stored embeddings equality "
        f"matrix visualization at {plot_path}."
    )

    plot_path = Path(*[validation_path, Filenames.onnx_embedding_differences_histogram])

    plot_differences_histogram(
        equality_checker=equality_checker,
        output_storage=export_storage,
        file_path=plot_path,
        bins=50,
        show=False,
    )
    context.log.info(
        f"[Embedding Validation]: ✅ Stored embeddings difference histogram at {plot_path}."
    )

    del equality_checker, torch_embeddings_np
