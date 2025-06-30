"""Assets for preprocessing EMAT sensor data and reference data."""

from os.path import join

from dagster import (
    AssetExecutionContext,
    asset,
)

from flowanalyzer.data.sensordata.bscan import (
    BScan,
    get_bscans_in_time,
    load_bscans_from_file,
    save_bscans_to_hdf5,
)
from flowanalyzer.data.sensordata.embedding import (
    Embedding,
    get_embeddings_in_time,
    save_embeddings_to_hdf5,
)
from flowanalyzer.data.sensordata.file import EmatSensorDataFile
from flowanalyzer.model.baseencoder import BaseEncoder
from flowanalyzer.model.utils import get_encoder_from_type
from flowanalyzer.preprocessing.configs import (
    CleanEmatSensorDataConfig,
    FilesConfig,
    ModelConfig,
    SampleEmatSensorDataConfig,
)
from flowanalyzer.preprocessing.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.preprocessing.ops.load import collect_sensor_files
from flowanalyzer.preprocessing.ops.sampling import sample_sensor_data
from flowanalyzer.utils.locations import get_data_path


@asset(group_name="preprocessing")
def sensor_files(
    context: AssetExecutionContext,
    config: FilesConfig,
) -> list[EmatSensorDataFile]:
    """Asset to collect sensor files."""
    sensor_dir = join(get_data_path(), config.input_dir)
    context.log.info(f"Loading EMAT sensor data from {sensor_dir} ")

    sensor_files = collect_sensor_files(
        data_path=sensor_dir,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.config_type,
        config_type=config.config_type,
        file_extension=config.file_pattern,
        logger=context.log,
    )
    return sensor_files


@asset(group_name="preprocessing")
def emat_sensor_data(sensor_files: list[EmatSensorDataFile]) -> list[BScan]:
    """Asset to load multiple EMAT sensor data files."""
    bscans = []
    for sensor_file in sensor_files:
        bscans.extend(load_bscans_from_file(sensor_file=sensor_file))

    return bscans


@asset(group_name="preprocessing")
def emat_sensor_data_cleaned(
    emat_sensor_data: list[BScan], config: CleanEmatSensorDataConfig
) -> list[BScan]:
    """Asset to clean EMAT sensor data."""
    return clean_emat_sensor_data(
        bscans=emat_sensor_data,
        interpolate=config.interpolate,
        interpolation_type=config.interpolation_type,
    )


@asset(group_name="preprocessing")
def emat_sensor_data_sampled(
    context: AssetExecutionContext,
    emat_sensor_data_cleaned: list[BScan],
    sensor_files: list[EmatSensorDataFile],
    config: SampleEmatSensorDataConfig,
) -> list[BScan]:
    """Asset to sample EMAT sensor data."""

    sensor_data = sample_sensor_data(
        sensor_data=emat_sensor_data_cleaned,
        ascan_stride=config.ascan_stride,
        ascan_start=config.ascan_start,
        ascan_stop=config.ascan_stop,
        bscan_len=config.bscan_len,
        bscan_stride=config.bscan_stride,
        apply_mean=config.apply_mean,
    )
    for file_idx, sensor_file in enumerate(sensor_files):
        file_bscans = get_bscans_in_time(
            bscans=sensor_data,
            start_time=int(sensor_file.unix_timestamp),
            end_time=sensor_files[file_idx + 1].unix_timestamp
            if file_idx + 1 < len(sensor_files)
            else None,
        )
        save_bscans_to_hdf5(context=context, bscans=file_bscans, filename=sensor_file.filename)
    return sensor_data


@asset(group_name="Fingerprint")
def encoder(config: ModelConfig) -> BaseEncoder:
    """Asset to load the encoder."""
    return get_encoder_from_type(id=config.id, type=config.type)


@asset(group_name="Fingerprint")
def emat_sensor_data_preprocessed(
    emat_sensor_data_sampled: list[BScan], encoder: BaseEncoder
) -> list[BScan]:
    """Asset to preprocess EMAT sensor data."""
    return encoder.preprocess_bscans(emat_sensor_data_sampled)


@asset(group_name="Fingerprint")
def emat_sensor_data_normalized(
    emat_sensor_data_preprocessed: list[BScan], encoder: BaseEncoder
) -> list[BScan]:
    """Asset to normalized EMAT sensor data."""
    return encoder.normalize_bscans(emat_sensor_data_preprocessed)


@asset(group_name="Fingerprint")
def emat_sensor_embeddings(
    emat_sensor_data_normalized: list[BScan], encoder: BaseEncoder
) -> list[Embedding]:
    """Asset to create embeddings from sampled EMAT sensor data."""
    return encoder.encode_bscans(emat_sensor_data_normalized)


@asset(group_name="Fingerprint")
def emat_sensor_embeddings_postprocessed(
    context: AssetExecutionContext,
    emat_sensor_embeddings: list[Embedding],
    sensor_files: list[EmatSensorDataFile],
    encoder: BaseEncoder,
) -> list[Embedding]:
    """Asset to postprocess embeddings from EMAT sensor data."""
    embeddings = encoder.postprocess_embeddings(emat_sensor_embeddings)
    for file_idx, sensor_file in enumerate(sensor_files):
        file_embeddings = get_embeddings_in_time(
            embeddings=embeddings,
            start_time=sensor_file.unix_timestamp,
            end_time=sensor_files[file_idx + 1].unix_timestamp
            if file_idx + 1 < len(sensor_files)
            else None,
        )
        save_embeddings_to_hdf5(context, embeddings=file_embeddings, filename=sensor_file.filename)
    return embeddings
