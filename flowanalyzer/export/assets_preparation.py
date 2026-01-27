"""Prepare test and validation data for the export process of fingerprint model."""

from pathlib import Path

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import BScan, load_bscans_from_file_list
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datasets.ops.utils import get_batch_list
from flowanalyzer.export.configs import ExportConfig
from flowanalyzer.fingerprint.configs import FingerprintProcessingConfig
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    BscanNormalizationParams,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.modelexportutils import get_onnx_model_path
from flowanalyzer.utils.filenames import Dirnames, Filenames
from flowanalyzer.utils.ioutils import check_batch_size_for_file
from flowanalyzer.utils.storeutils import save_numpy, store_in_json
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_export_dir(
    context: AssetExecutionContext,
    fp_model: BaseAutoEncoder,
):
    """Get the ONNX export directory for the given fingerprint model."""

    export_dir: Path = get_onnx_model_path(fp_model=fp_model)
    context.log.info(f"Build directory for ONNX export: {export_dir}")
    return Output(export_dir)


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_model_routines(
    context: AssetExecutionContext,
    ox_export_dir: Path,
    fp_model: BaseAutoEncoder,
):
    """Store the data processing routines used during training of the fingerprint model
    in the export directory.
    """

    export_storage = context.resources.export_storage
    routines_dict = {}
    routines_path = Path(*[ox_export_dir, Dirnames.routines])

    loading_config = load_config_from_run(
        run_id=fp_model.run_id,
        config_class=LoadMeasurementsConfig,
        subdir="",
        logger=context.log,
    )
    store_in_json(
        output_storage=export_storage,
        file_path=Path(*[routines_path, Filenames.loading_routine]),
        data=loading_config.model_dump(),
    )
    routines_dict[loading_config.__class__.__name__] = loading_config

    cleaning_config = load_config_from_run(
        run_id=fp_model.run_id,
        config_class=CleaningConfig,
        subdir="",
        logger=context.log,
    )
    store_in_json(
        output_storage=export_storage,
        file_path=Path(*[routines_path, Filenames.cleaning_routine]),
        data=cleaning_config.model_dump(),
    )
    routines_dict[cleaning_config.__class__.__name__] = cleaning_config

    sampling_config = load_config_from_run(
        run_id=fp_model.run_id,
        config_class=SamplingConfig,
        subdir="",
        logger=context.log,
    )
    store_in_json(
        output_storage=export_storage,
        file_path=Path(*[routines_path, Filenames.sampling_routine]),
        data=sampling_config.model_dump(),
    )
    routines_dict[sampling_config.__class__.__name__] = sampling_config
    context.log.info(
        f"✅ Stored data {len(routines_dict)} processing routines"
        f" in export directory {routines_path}."
    )
    return Output(routines_dict)


@asset(required_resource_keys={"export_storage"}, group_name="fp_model_onnx_export")
def ox_model_parameters(
    context: AssetExecutionContext,
    ox_export_dir: Path,
    fp_model: BaseAutoEncoder,
):
    """Store the data processing parameters used during training of the fingerprint model
    in the export directory.
    """

    export_storage = context.resources.export_storage
    parameters_dict = {}
    parameters_path = Path(*[ox_export_dir, Dirnames.parameters])

    normalization_parameters = load_parameters_from_run(
        parameters_class=BscanNormalizationParams,
        run_id=fp_model.run_id,
        subdir="",
        logger=context.log,
    )
    save_numpy(
        output_storage=export_storage,
        file_path=Path(*[parameters_path, Filenames.normalization_parameters]),
        data=normalization_parameters.as_dict(),
    )
    parameters_dict[normalization_parameters.__class__.__name__] = normalization_parameters

    context.log.info(
        f"✅ Stored data {len(parameters_dict)} processing parameters"
        f" in export directory {parameters_path}."
    )
    return Output(parameters_dict)


@asset(group_name="fp_model_onnx_export")
def ox_bscans_channeled(  # noqa: PLR0913
    context: AssetExecutionContext,
    fp_model: BaseAutoEncoder,
    sensor_files: list[EmatSensorDataFile],
    config: FingerprintProcessingConfig,
    ox_model_routines: dict,
    ox_model_parameters: dict,
) -> list[BScan]:
    """Get channeled BScans from the fingerprint model for export."""

    batch_size = check_batch_size_for_file(
        sensor_files=sensor_files,
        measurements_to_load=ox_model_routines[
            LoadMeasurementsConfig.__name__
        ].measurements_to_load,
        batch_size_in=config.batch_size,
        logger=context.log,
        cleaned=False,
    )

    batch_list = get_batch_list(sensor_files, batch_size)

    bscans_channeled = []
    for batch_index, batch_files in enumerate(batch_list):
        context.log.info(
            f"📊 Batchwise preprocessing of test"
            f" and validation data --> batch {batch_index + 1} / {len(batch_list)}"
        )

        bscans_loaded = load_bscans_from_file_list(
            sensor_files=batch_files,
            measurements_to_load=ox_model_routines[
                LoadMeasurementsConfig.__name__
            ].measurements_to_load,
            logger=context.log,
        )
        bscans_cleaned = clean_emat_sensor_data(
            logger=context.log,
            bscans=bscans_loaded,
            interpolate=ox_model_routines[CleaningConfig.__name__].interpolate,
            interpolation_type=ox_model_routines[CleaningConfig.__name__].interpolation_type,
        )
        bscans_sampled = sample_emat_sensor_data(
            bscans=bscans_cleaned,
            ascan_start=ox_model_routines[SamplingConfig.__name__].ascan_start,
            ascan_stop=ox_model_routines[SamplingConfig.__name__].ascan_stop,
            a_scan_stride=ox_model_routines[SamplingConfig.__name__].a_scan_stride,
            num_of_partitions=ox_model_routines[SamplingConfig.__name__].num_of_partitions,
        )
        bscans_normalized = ox_model_parameters[BscanNormalizationParams.__name__].apply(
            data=bscans_sampled,
            logger=context.log,
        )

        bscans_channeled.extend(fp_model.channel_bscans(bscans_normalized))

    context.log.info(f"✅ Processed {len(bscans_channeled)} BScans for ONNX export pipeline.")
    return bscans_channeled


@multi_asset(
    group_name="fp_model_onnx_export",
    outs={
        "ox_bscans_transformed": AssetOut(),
        "ox_torch_embeddings": AssetOut(),
        "ox_torch_reconstructed_bscans": AssetOut(is_required=False),
    },
)
def ox_prepare_export(
    context: AssetExecutionContext,
    fp_model: BaseAutoEncoder,
    ox_bscans_channeled: list[BScan],
    config: ExportConfig,
):
    """Prepare data required for the export process of fingerprint model.
    It is assumed that any fingerprint model used here has an encoder and
    an optional decoder (-> ResNet).
    """

    fp_model.encoder.eval()
    decoder = getattr(fp_model, "decoder", None)
    decoder.eval() if decoder is not None else None

    bscans_transformed = []
    torch_embeddings = []
    bscans_reconstructed = []

    for bscan in ox_bscans_channeled:
        bscan_transformed = fp_model.get_input_bscan_tensor(bscan=bscan)
        bscans_transformed.append(bscan_transformed)

        embedding = fp_model.encoder(bscan_transformed)
        torch_embeddings.append(embedding)

        if not config.skip_decoder_export and decoder:
            bscan_reconstructed = decoder(embedding)
            bscans_reconstructed.append(bscan_reconstructed)

    context.log.info(
        f"📊 Prepared {len(bscans_transformed)} input BScans for ONNX export and validation."
    )
    context.log.info(
        f"🔢 Prepared {len(torch_embeddings)} embeddings for ONNX export and validation."
    )

    yield Output(bscans_transformed, output_name="ox_bscans_transformed")
    yield Output(torch_embeddings, output_name="ox_torch_embeddings")

    if bscans_reconstructed:
        context.log.info(
            f"🔄 Prepared {len(bscans_reconstructed)} reconstructed BScans"
            " for ONNX export and validation."
        )
        yield Output(bscans_reconstructed, output_name="ox_torch_reconstructed_bscans")
    else:
        context.log.info(
            "⚠️ Decoder export will be skipped - no reconstructed BScans prepared for validation."
        )
