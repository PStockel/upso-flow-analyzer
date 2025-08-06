"""Assets for preprocessing EMAT sensor data and reference data."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.data.sensordata.bscan import (
    BScan,
    load_bscans_from_file_list,
    save_bscans_to_hdf5,
)
from flowanalyzer.data.sensordata.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.preprocessing.configs import (
    CleanEmatSensorDataConfig,
    LoadEmatSensorDataConfig,
    NormalizationParametersConfig,
    SampleEmatSensorDataConfig,
)
from flowanalyzer.preprocessing.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.preprocessing.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.preprocessing.ops.sampling import sample_emat_sensor_data
from flowanalyzer.utils.filenames import Jobnames


@multi_asset(
    required_resource_keys={"input_storage"},
    group_name="preprocessing",
    outs={
        "emat_sensor_files": AssetOut(),
        "emat_sensor_data_loaded": AssetOut(),
    },
)
def load_emat_sensor_files(context: AssetExecutionContext, config: LoadEmatSensorDataConfig):
    """Asset to collect and load EMAT sensor files."""

    input_storage: DataStorage = context.resources.input_storage

    context.log.info(f"Loading EMAT sensor data from {input_storage.base_path} ")
    emat_sensor_files = collect_sensor_files(
        data_storage=input_storage,
        start_time=config.start_time,
        stop_time=config.stop_time,
        config_type=config.config_type,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=context.log,
    )

    bscans_loaded = load_bscans_from_file_list(
        sensor_files=emat_sensor_files,
        data_storage=input_storage,
        measurements_to_load=config.measurements_to_load,
    )
    context.log.info(
        f"Loaded {len(bscans_loaded)} BScans from {len(emat_sensor_files)} files in "
        f"{input_storage.base_path} "
    )
    yield Output(emat_sensor_files, output_name="emat_sensor_files")
    yield Output(bscans_loaded, output_name="emat_sensor_data_loaded")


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


@asset(required_resource_keys={"output_storage"}, group_name="preprocessing")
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
    if config.save:
        save_bscans_to_hdf5(
            data_storage=context.resources.output_storage,
            logger=context.log,
            bscans=bscans_sampled,
            sensor_files=emat_sensor_files,
            subdir=context.job_name,
        )

    return bscans_sampled


@asset(required_resource_keys={"output_storage"}, group_name="normalization_inference")
def emat_sensor_data_normalized(
    context: AssetExecutionContext, emat_sensor_data_sampled
) -> list[BScan]:
    """Asset to normalize sampled EMAT sensor data."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=Jobnames.preprocessing_train,
        logger=context.log,
    )

    bscans_normalized = normalize_emat_sensor_data(
        bscans=emat_sensor_data_sampled,
        normalization_parameters=normalization_parameters,
        logger=context.log,
    )

    return bscans_normalized


@asset(required_resource_keys={"output_storage"}, group_name="normalization_train")
def normalization_parameters(
    context: AssetExecutionContext, emat_sensor_data_sampled, config: NormalizationParametersConfig
):
    """Asset to normalize sampled EMAT sensor data."""
    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage, subdir=context.job_name, logger=context.log
    )
    if config.reset_parameters:
        normalization_parameters.reset(
            data_storage=context.resources.output_storage,
            subdir=context.job_name,
            logger=context.log,
        )
    normalization_parameters.update(
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        bscans=emat_sensor_data_sampled,
        window_size=config.window_size,
        logger=context.log,
    )
