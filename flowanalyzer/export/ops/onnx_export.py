"""Ops for exporting fingerprint models to ONNX format.

This module contains ops for the complete ONNX export pipeline:
- Stage 1: Setup & data preparation
- Stage 2: ONNX model export (encoder/decoder)
- Stage 3: Benchmarking PyTorch vs ONNX
- Stage 4: Validation of exported models
"""

from pathlib import Path

import numpy as np
import torch

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.benchmarking.torchonnxarena.torchonnxarenarun import TorchOnnxArenaRun
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import BScan, load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.ops.utils import get_batch_list
from flowanalyzer.export.configs import (
    EmbeddingValidationConfig,
    ExportConfig,
    TorchOnnxArenaConfig,
)
from flowanalyzer.export.core.pytorchexport import PytorchToOnnxExporter
from flowanalyzer.export.utils import plot_differences_histogram, plot_embedding_equality_matrix
from flowanalyzer.fingerprint.configs import FingerprintProcessingConfig
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.modelexportutils import get_onnx_model_path
from flowanalyzer.model.onnxutils import load_onnx_session, run_onnx_inference
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.ioutils import check_batch_size_for_file
from flowanalyzer.utils.storeutils import save_numpy, store_in_json
from flowanalyzer.validation.arrayequalitycheck import ArrayEqualityCheck
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


@op(required_resource_keys={"export_storage"})
def create_export_directory_op(
    context: OpExecutionContext,
    fp_model: BaseAutoEncoder,
) -> Path:
    """Get the ONNX export directory for the given fingerprint model.

    Creates the export directory path based on the model's MLflow run ID.

    Args:
        context: Dagster op execution context providing resources and logging.
        fp_model: The fingerprint model to export.

    Returns:
        Path to the export directory.
    """
    export_dir: Path = get_onnx_model_path(fp_model=fp_model)
    context.log.info(f"Build directory for ONNX export: {export_dir}")
    return export_dir


@op(required_resource_keys={"export_storage"})
def extract_model_routines_op(
    context: OpExecutionContext,
    export_dir: Path,
    fp_model: BaseAutoEncoder,
) -> dict:
    """Store the data processing routines used during training of the fingerprint model.

    Extracts and stores loading, cleaning, and sampling configurations from the
    model's MLflow run to the export directory.

    Args:
        context: Dagster op execution context providing resources and logging.
        export_dir: Path to the ONNX export directory.
        fp_model: The fingerprint model containing the run_id.

    Returns:
        Dictionary mapping config class names to their loaded instances.
    """
    export_storage = context.resources.export_storage
    routines_dict = {}
    routines_path = Path(export_dir, Dirnames.routines)

    loading_config = load_config_from_run(
        run_id=fp_model.run_id,
        config_class=LoadMeasurementsConfig,
        subdir="",
        logger=context.log,
    )
    store_in_json(
        output_storage=export_storage,
        file_path=Path(routines_path, Filenames.loading_routine),
        data=loading_config.model_dump(),
    )
    routines_dict[LoadMeasurementsConfig.__name__] = loading_config

    cleaning_config = load_config_from_run(
        run_id=fp_model.run_id,
        config_class=CleaningConfig,
        subdir="",
        logger=context.log,
    )
    store_in_json(
        output_storage=export_storage,
        file_path=Path(routines_path, Filenames.cleaning_routine),
        data=cleaning_config.model_dump(),
    )
    routines_dict[CleaningConfig.__name__] = cleaning_config

    sampling_config = load_config_from_run(
        run_id=fp_model.run_id,
        config_class=SamplingConfig,
        subdir="",
        logger=context.log,
    )
    store_in_json(
        output_storage=export_storage,
        file_path=Path(routines_path, Filenames.sampling_routine),
        data=sampling_config.model_dump(),
    )
    routines_dict[SamplingConfig.__name__] = sampling_config

    context.log.info(
        f"Stored data {len(routines_dict)} processing routines in export directory {routines_path}."
    )
    return routines_dict


@op(required_resource_keys={"export_storage"})
def extract_model_parameters_op(
    context: OpExecutionContext,
    export_dir: Path,
    fp_model: BaseAutoEncoder,
) -> dict:
    """Store the data processing parameters used during training of the fingerprint model.

    Extracts and stores normalization parameters from the model's MLflow run
    to the export directory.

    Args:
        context: Dagster op execution context providing resources and logging.
        export_dir: Path to the ONNX export directory.
        fp_model: The fingerprint model containing the run_id.

    Returns:
        Dictionary mapping parameter class names to their loaded instances.
    """
    export_storage = context.resources.export_storage
    parameters_dict = {}
    parameters_path = Path(export_dir, Dirnames.parameters)

    normalization_parameters = load_parameters_from_run(
        parameters_class=BscanNormalizationParams,
        run_id=fp_model.run_id,
        subdir="",
        logger=context.log,
    )
    save_numpy(
        output_storage=export_storage,
        file_path=Path(parameters_path, Filenames.normalization_parameters),
        data=normalization_parameters.as_dict(),
    )
    parameters_dict[BscanNormalizationParams.__name__] = normalization_parameters

    context.log.info(
        f"Stored data {len(parameters_dict)} processing parameters"
        f" in export directory {parameters_path}."
    )
    return parameters_dict


@op
def prepare_channeled_bscans_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder,
    model_routines: dict,
    model_parameters: dict,
    config: FingerprintProcessingConfig,
) -> list[BScan]:
    """Get channeled BScans from sensor files for export.

    Loads, cleans, samples, normalizes, and channels B-scans using the model's
    preprocessing routines and parameters.

    Args:
        context: Dagster op execution context providing logging.
        sensor_files: List of sensor files to process.
        fp_model: The fingerprint model for channeling B-scans.
        model_routines: Dictionary of preprocessing routines (loading, cleaning, sampling).
        model_parameters: Dictionary of preprocessing parameters (normalization).
        config: Configuration with batch_size for processing.

    Returns:
        List of channeled B-scans ready for export.
    """
    batch_size = check_batch_size_for_file(
        sensor_files=sensor_files,
        measurements_to_load=model_routines[LoadMeasurementsConfig.__name__].measurements_to_load,
        batch_size_in=config.batch_size,
        logger=context.log,
        cleaned=False,
    )

    batch_list = get_batch_list(sensor_files, batch_size)

    bscans_channeled = []
    for batch_index, batch_files in enumerate(batch_list):
        context.log.info(
            f"Batchwise preprocessing of test"
            f" and validation data --> batch {batch_index + 1} / {len(batch_list)}"
        )

        bscans_loaded = load_bscans_from_file_list(
            sensor_files=batch_files,
            measurements_to_load=model_routines[
                LoadMeasurementsConfig.__name__
            ].measurements_to_load,
            logger=context.log,
        )
        bscans_cleaned = clean_emat_sensor_data(
            logger=context.log,
            bscans=bscans_loaded,
            interpolate=model_routines[CleaningConfig.__name__].interpolate,
            interpolation_type=model_routines[CleaningConfig.__name__].interpolation_type,
        )
        bscans_sampled = sample_emat_sensor_data(
            bscans=bscans_cleaned,
            ascan_start=model_routines[SamplingConfig.__name__].ascan_start,
            ascan_stop=model_routines[SamplingConfig.__name__].ascan_stop,
            a_scan_stride=model_routines[SamplingConfig.__name__].a_scan_stride,
            num_of_partitions=model_routines[SamplingConfig.__name__].num_of_partitions,
        )
        bscans_normalized = model_parameters[BscanNormalizationParams.__name__].apply(
            data=bscans_sampled,
            logger=context.log,
        )

        bscans_channeled.extend(fp_model.channel_bscans(bscans_normalized))

    context.log.info(f"Processed {len(bscans_channeled)} BScans for ONNX export pipeline.")
    return bscans_channeled


@op(
    out={
        "bscans_transformed": Out(),
        "torch_embeddings": Out(),
        "torch_reconstructed": Out(is_required=False),
    }
)
def prepare_export_data_op(
    context: OpExecutionContext,
    fp_model: BaseAutoEncoder,
    bscans_channeled: list[BScan],
    config: ExportConfig,
) -> tuple[
    Output[list[torch.Tensor]],
    Output[list[torch.Tensor]],
    Output[list[torch.Tensor] | None],
]:
    """Prepare data required for the export process of fingerprint model.

    Transforms B-scans to tensors and computes PyTorch embeddings (and optionally
    reconstructed B-scans) for comparison with ONNX outputs.

    Args:
        context: Dagster op execution context providing logging.
        fp_model: The fingerprint model with encoder (and optional decoder).
        bscans_channeled: List of channeled B-scans to process.
        config: Export configuration with skip_decoder_export flag.

    Returns:
        Tuple of Output objects containing:
        - bscans_transformed: List of transformed B-scan tensors
        - torch_embeddings: List of PyTorch embedding tensors
        - torch_reconstructed: List of reconstructed B-scans (or None if decoder skipped)
    """
    fp_model.encoder.eval()
    decoder = getattr(fp_model, "decoder", None)
    if decoder is not None:
        decoder.eval()

    bscans_transformed: list[torch.Tensor] = []
    torch_embeddings: list[torch.Tensor] = []
    bscans_reconstructed: list[torch.Tensor] = []

    for bscan in bscans_channeled:
        bscan_transformed = fp_model.get_input_bscan_tensor(bscan=bscan)
        bscans_transformed.append(bscan_transformed)

        embedding = fp_model.encoder(bscan_transformed)
        torch_embeddings.append(embedding)

        if not config.skip_decoder_export and decoder:
            bscan_reconstructed = decoder(embedding)
            bscans_reconstructed.append(bscan_reconstructed)

    context.log.info(f"Prepared {len(bscans_transformed)} input BScans for ONNX export.")
    context.log.info(f"Prepared {len(torch_embeddings)} embeddings for ONNX validation.")

    if bscans_reconstructed:
        context.log.info(
            f"Prepared {len(bscans_reconstructed)} reconstructed BScans for ONNX validation."
        )
        return (
            Output(bscans_transformed, output_name="bscans_transformed"),
            Output(torch_embeddings, output_name="torch_embeddings"),
            Output(bscans_reconstructed, output_name="torch_reconstructed"),
        )

    context.log.info("Decoder export will be skipped - no reconstructed BScans prepared.")
    return (
        Output(bscans_transformed, output_name="bscans_transformed"),
        Output(torch_embeddings, output_name="torch_embeddings"),
        Output(None, output_name="torch_reconstructed"),
    )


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
        outputs = run_onnx_inference(ort_session, inputs)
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
        outputs = run_onnx_inference(ort_session, inputs)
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
