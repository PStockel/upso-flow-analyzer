"""Assets for preprocessing EMAT sensor data and reference data."""

from os.path import join

from dagster import (
    AssetExecutionContext,
    asset,
)

from flowanalyzer.data.sensordata.bscan import (
    BScan,
    load_bscans_from_file_list,
    save_bscans_to_hdf5,
)
from flowanalyzer.data.sensordata.file import EmatSensorDataFile
from flowanalyzer.preprocessing.configs import (
    CleanEmatSensorDataConfig,
    FilesConfig,
    LoadEmatSensorDataConfig,
    NormalizationParametersConfig,
    SampleEmatSensorDataConfig,
)
from flowanalyzer.preprocessing.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.preprocessing.ops.load import collect_sensor_files
from flowanalyzer.preprocessing.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.preprocessing.ops.sampling import sample_emat_sensor_data
from flowanalyzer.utils.locations import get_data_path


@asset(group_name="preprocessing")
def emat_sensor_files(
    context: AssetExecutionContext, config: FilesConfig
) -> list[EmatSensorDataFile]:
    """Asset to collect sensor files."""

    sensor_dir = join(get_data_path(), config.input_dir)
    context.log.info(f"Loading EMAT sensor data from {sensor_dir} ")

    emat_sensor_files = collect_sensor_files(
        data_path=sensor_dir,
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.config_type,
        config_type=config.config_type,
        file_extension=config.file_pattern,
        logger=context.log,
    )

    return emat_sensor_files


@asset(group_name="preprocessing")
def emat_sensor_data_loaded(
    emat_sensor_files: list[EmatSensorDataFile], config: LoadEmatSensorDataConfig
) -> list[BScan]:
    """Asset to load multiple EMAT sensor data files."""

    bscans_loaded = load_bscans_from_file_list(
        sensor_file_list=emat_sensor_files, measurements_to_load=config.measurements_to_load
    )

    return bscans_loaded


@asset(group_name="preprocessing")
def emat_sensor_data_cleaned(
    context: AssetExecutionContext,
    emat_sensor_data_loaded: list[BScan],
    config: CleanEmatSensorDataConfig,
) -> list[BScan]:
    """Asset to clean EMAT sensor data."""

    bscans_cleaned = clean_emat_sensor_data(
        logger=context.log,
        bscans=emat_sensor_data_loaded,
        interpolate=config.interpolate,
        interpolation_type=config.interpolation_type,
    )

    return bscans_cleaned


@asset(group_name="preprocessing")
def emat_sensor_data_sampled(
    context: AssetExecutionContext,
    emat_sensor_data_cleaned: list[BScan],
    emat_sensor_files: list[EmatSensorDataFile],
    config: SampleEmatSensorDataConfig,
) -> list[BScan]:
    """Asset to sample EMAT sensor data."""

    bscans_sampled = sample_emat_sensor_data(
        bscans=emat_sensor_data_cleaned,
        ascan_start=config.ascan_start,
        ascan_stop=config.ascan_stop,
        a_scan_stride=config.a_scan_stride,
        num_of_partitions=config.num_of_partitions,
    )

    save_bscans_to_hdf5(logger=context.log, bscans=bscans_sampled, sensor_files=emat_sensor_files)

    return bscans_sampled


@asset(group_name="normalization_inference")
def emat_sensor_data_normalized(
    context: AssetExecutionContext, emat_sensor_data_sampled
) -> list[BScan]:
    """Asset to normalize sampled EMAT sensor data."""

    normalization_parameters = NormalizationParameters.load(logger=context.log)

    bscans_normalized = normalize_emat_sensor_data(
        bscans=emat_sensor_data_sampled,
        normalization_parameters=normalization_parameters,
        logger=context.log,
    )

    return bscans_normalized


@asset(group_name="normalization_train")
def normalization_parameters(
    context: AssetExecutionContext, emat_sensor_data_sampled, config: NormalizationParametersConfig
):
    """Asset to normalize sampled EMAT sensor data."""

    normalization_parameters = NormalizationParameters.load(logger=context.log)
    if config.reset_parameters:
        normalization_parameters.reset(logger=context.log)
    normalization_parameters.update(
        bscans=emat_sensor_data_sampled,
        window_size=config.window_size,
        logger=context.log,
    )
