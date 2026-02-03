"""Assets for exporting and validating the decoder of fingerprint models in ONNX format."""

from pathlib import Path

import numpy as np
import torch

from dagster import AssetExecutionContext, Output, asset
from flowanalyzer.benchmarking.torchonnxarena.torchonnxarenarun import TorchOnnxArenaRun
from flowanalyzer.export.configs import EmbeddingValidationConfig, TorchOnnxArenaConfig
from flowanalyzer.export.ops.pytorchexport import PytorchToOnnxExporter
from flowanalyzer.export.utils import plot_differences_histogram
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.storeutils import store_in_json
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck


@asset(
    required_resource_keys={"export_storage"},
    group_name="fp_model_onnx_export",
)
def ox_decoder(
    context: AssetExecutionContext,
    ox_export_dir: Path,
    fp_model: BaseAutoEncoder,
    ox_torch_embeddings: list[torch.Tensor],
    ox_torch_reconstructed_bscans: list[torch.Tensor] | None,
):
    """Exports the decoder of the given fingerprint model to ONNX format and stores"""

    export_storage = context.resources.export_storage

    context.log.info(
        f"🚀 Exporting decoder of fingerprint model in ONNX format to: {ox_export_dir}"
    )

    exporter = PytorchToOnnxExporter()

    decoder_export_path = exporter.export_to_storage(
        model=fp_model.decoder,
        test_input=ox_torch_embeddings[0],
        data_storage=export_storage,
        export_path=ox_export_dir / Filenames.onnx_decoder,
        logger=context.log,
    )
    context.log.info(f"📦 Decoder exported to ONNX format at: {decoder_export_path}")

    return Output(decoder_export_path)


@asset(
    required_resource_keys={"export_storage"},
    group_name="fp_model_onnx_export",
)
def ox_decoder_benchmark(
    context: AssetExecutionContext,
    ox_decoder: Path | None,
    fp_model: BaseAutoEncoder,
    ox_torch_embeddings: list[torch.Tensor],
    config: TorchOnnxArenaConfig,
):
    """Benchmarks the exported ONNX decoder model in comparison to its torch pendant"""

    if ox_decoder is None:
        context.log.warning("⚠️ No decoder available - skipped benchmarking of ONNX decoder.")
        return

    export_storage = context.resources.export_storage
    torchonnx_benchmarker = TorchOnnxArenaRun(config)

    benchmark_path = Path(
        *[ox_decoder.parent, Dirnames.torch_onnx_benchmark, Dirnames.decoder_benchmark]
    )

    context.log.info(f"[Benchmarking]: ⚡ Performance benchmark decoder model at: {ox_decoder}")
    torchonnx_benchmarker.benchmark_and_compare_models(
        pytorch_model=fp_model.decoder,
        onnx_path=ox_decoder,
        test_input=ox_torch_embeddings[0],
        output_storage=export_storage,
        subfolder=benchmark_path,
        logger=context.log,
    )
    context.log.info(f"[Benchmarking]: 🏁 Decoder benchmarking report saved at: {benchmark_path}")
    for recommendation in torchonnx_benchmarker.recommendations:
        context.log.info(f"[Benchmarking]: Decoder recommendation: {recommendation}")


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_reconstructed_bscans(
    context: AssetExecutionContext,
    ox_decoder: Path | None,
    ox_torch_embeddings: list[torch.Tensor],
) -> np.ndarray | None:
    """Reconstructs B-scans using the exported ONNX decoder model."""
    export_storage = context.resources.export_storage

    context.log.info(f"🖼️ Reconstructing B-scans using ONNX decoder model at: {ox_decoder}")

    ort_session, input_names = load_onnx_session(storage=export_storage, path=ox_decoder)
    reconstructed_bscans = []
    for i, embedding in enumerate(ox_torch_embeddings):
        if i % 25 == 0:
            context.log.info(f"📊 Processing embedding {i + 1}/{len(ox_torch_embeddings)}")

        inputs = {input_names[0]: embedding}
        outputs = run_onnx_inference(ort_session, inputs)
        reconstructed_bscans.append(outputs[0])

    reconstructed_bscans = np.squeeze(np.array(reconstructed_bscans))
    context.log.info(
        f"✅ Successfully generated {reconstructed_bscans.shape[0]} "
        f"ONNX reconstructed B-scans (shape: {reconstructed_bscans.shape})"
    )
    return reconstructed_bscans


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_reconstructed_bscan_validation(
    context: AssetExecutionContext,
    ox_decoder: Path | None,
    ox_torch_reconstructed_bscans: list[torch.Tensor],
    ox_reconstructed_bscans: np.ndarray | None,
    config: EmbeddingValidationConfig,
):
    """Validates the ONNX reconstructed B-scans against the original
    torch model reconstructed B-scans."""

    export_storage = context.resources.export_storage
    validation_path = Path(*[ox_decoder.parent, Dirnames.onnx_reconstructed_bscan_validation])

    context.log.info(
        "[Rec. Bscan Validation]: 🔍 Validating BScan reconstructions (ONNX vs PyTorch)"
    )

    torch_reconstructed_bscans_np = np.array(
        [bscan.detach().cpu().numpy().squeeze() for bscan in ox_torch_reconstructed_bscans]
    ).squeeze()

    equality_checker = ArrayEqualityCheck(
        original_array=torch_reconstructed_bscans_np,
        target_array=ox_reconstructed_bscans,
        absolute_tolerance=config.absolute_tolerance,
    )
    if not equality_checker.equal:
        context.log.warning(
            f"[Rec. Bscan Validation]: ⚠️ ONNX and PyTorch reconstructed B-scans mismatch "
            f"(abs_tol: {config.absolute_tolerance:.2e}, "
            f"rel_tol: {equality_checker.relative_tolerance:.2e})"
        )
        for key, value in equality_checker.report.items():
            context.log.warning(f"[Rec. Bscan Validation]: Report --- {key}: {value}")
    else:
        context.log.info(
            f"[Rec. Bscan Validation]: ✅ ONNX and PyTorch reconstructed B-scans match "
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
        f"[Rec. Bscan Validation]: ✅ Stored B-scan validation report at {report_path}."
    )

    # TODO(Daniel): Implement heatmap visualization for reconstructed B-scan validation
    # Currently no priority as in most cases only the encoder is exported.
    plot_path = Path(*[validation_path, Filenames.onnx_reconstructed_bscan_differences_histogram])
    plot_differences_histogram(
        equality_checker=equality_checker,
        output_storage=export_storage,
        file_path=plot_path,
        show=False,
    )

    context.log.info(
        f"[Rec. Bscan Validation]: ✅ Stored B-scan difference histogram at {plot_path}."
    )
    del equality_checker, torch_reconstructed_bscans_np
