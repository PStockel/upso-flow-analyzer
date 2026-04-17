"""Contains ops for preparing data and routines for exporting fingerprint models."""

from pathlib import Path

import torch

from dagster import OpExecutionContext, Out, Output, op
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import BScan, load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.core.utils import get_batch_list
from flowanalyzer.export.configs import ExportConfig
from flowanalyzer.fingerprint.configs import FingerprintProcessingConfig
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.modelexportutils import get_onnx_model_path
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.ioutils import check_batch_size_for_file
from flowanalyzer.utils.storeutils import save_numpy, store_in_json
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

    batch_list = get_batch_list(items=sensor_files, batch_size=batch_size)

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
