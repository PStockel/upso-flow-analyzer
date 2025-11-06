"""Assets for fingerprint fitting of EMAT sensor data."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.data.configs import LoadEmatSensorDataConfig
from flowanalyzer.data.sensor.bscan import BScan, load_bscans_from_file_list, save_bscans_to_hdf5
from flowanalyzer.data.sensor.embedding import Embedding
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.configs import (
    CleaningConfig,
    ModelConfig,
    NormalizationParametersConfig,
    PostprocessingConfig,
    SamplingConfig,
)
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.postprocessing import PostprocessingParameters
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.model.versioning import log_abstract_model, log_dagster_run, log_sensor_data
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Jobnames


@multi_asset(
    required_resource_keys={"input_storage"},
    group_name="fingerprint_fitting",
    outs={
        "fp_bscans": AssetOut(),
        "fp_bscan_loading_dict": AssetOut(),
    },
)
def fp_load_bscans(  # TODO: to be removed when batching is implemented
    context: AssetExecutionContext,
    config: LoadEmatSensorDataConfig,
    sensor_files: list[EmatSensorDataFile],
    sensor_files_dict: dict,
):
    """Asset to collect and load EMAT sensor files."""
    input_storage: DataStorage = context.resources.input_storage

    context.log.info(
        f"Loading EMAT sensor data from {len(sensor_files)} files in {input_storage.base_path} "
    )

    bscans_loaded = load_bscans_from_file_list(
        sensor_files=sensor_files,
        measurements_to_load=config.measurements_to_load,
        logger=context.log,
    )
    context.log.info(
        f"Loaded {len(bscans_loaded)} BScans from {len(sensor_files)} files in "
        f"{input_storage.base_path} ",
    )
    bscans_loading_dict = {**sensor_files_dict, **config.model_dump()}
    yield Output(bscans_loaded, output_name="fp_bscans")
    yield Output(bscans_loading_dict, output_name="fp_bscan_loading_dict")


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="fingerprint_model",
)
def fp_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> BaseAutoEncoder | None:
    """Asset to load fingerprint model."""

    if not context.resources.set_configuration:
        fingerprint_model = get_model_from_class(
            model_name=config.registered_model_name,
            model_class=config.model_class,
            run_id=config.run_id,
            version=config.version,
            alias=config.alias,
        )
        if fingerprint_model is None:
            context.log.error(
                f"No module found for model {config.registered_model_name} "
                f"of class {config.model_class} and version {config.version}.",
            )

        return fingerprint_model


@multi_asset(
    group_name="fingerprint_fitting",
    outs={"fp_bscans_cleaned": AssetOut(), "fp_bscan_cleaning_dict": AssetOut()},
)
def fp_clean_bscans(
    context: AssetExecutionContext,
    fp_bscans: list[BScan],
    fp_model: BaseAutoEncoder,
    config: CleaningConfig,
):
    """Asset to clean EMAT sensor data."""

    if fp_model.cleaning:
        cleaning_dict = fp_model.cleaning
    else:
        cleaning_dict = config.model_dump()

    bscans_cleaned = clean_emat_sensor_data(
        logger=context.log,
        bscans=fp_bscans,
        interpolate=cleaning_dict["interpolate"],
        interpolation_type=cleaning_dict["interpolation_type"],
    )

    yield Output(bscans_cleaned, output_name="fp_bscans_cleaned")
    yield Output(cleaning_dict, output_name="fp_bscan_cleaning_dict")


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="fingerprint_fitting",
    outs={"fp_bscans_sampled": AssetOut(), "fp_bscan_sampling_dict": AssetOut()},
)
def fb_sample_bscans(
    context: AssetExecutionContext,
    fp_bscans_cleaned: list[BScan],
    fp_model: BaseAutoEncoder,
    config: SamplingConfig,
):
    """Asset to sample EMAT sensor data."""
    if fp_model.sampling:
        sampling_dict = fp_model.sampling
    else:
        sampling_dict = config.model_dump()

    bscans_sampled = sample_emat_sensor_data(
        bscans=fp_bscans_cleaned,
        ascan_start=sampling_dict["ascan_start"],
        ascan_stop=sampling_dict["ascan_stop"],
        a_scan_stride=sampling_dict["a_scan_stride"],
        num_of_partitions=sampling_dict["num_of_partitions"],
    )

    if sampling_dict["save"] and context.job_name == Jobnames.fingerprint_inference:
        save_bscans_to_hdf5(
            data_storage=context.resources.output_storage,
            logger=context.log,
            bscans=bscans_sampled,
            subdir=context.job_name,
        )

    yield Output(bscans_sampled, output_name="fp_bscans_sampled")
    yield Output(sampling_dict, output_name="fp_bscan_sampling_dict")


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="fingerprint_fitting",
    outs={
        "fp_bscans_normalized_train": AssetOut(),
        "fp_normalization_parameters": AssetOut(),
    },
)
def fp_normalize_bscans_train(
    context: AssetExecutionContext,
    fp_bscans_sampled: list[BScan],
    fp_model: BaseAutoEncoder,
    config: NormalizationParametersConfig,
):
    """Asset to calculate normalization parameters and normalize sampled EMAT sensor data in
    fingerprint fitting pipeline."""

    if fp_model.normalization_parameters is None or config.reset_parameters:
        normalization_parameters = NormalizationParameters()
    else:
        normalization_parameters = fp_model.normalization_parameters

    normalization_parameters.update(
        bscans=fp_bscans_sampled,
        update_factor=config.update_factor,
        logger=context.log,
    )

    bscans_normalized = normalize_emat_sensor_data(
        bscans=fp_bscans_sampled,
        normalization_parameters=normalization_parameters,
        logger=context.log,
    )

    yield Output(bscans_normalized, output_name="fp_bscans_normalized_train")
    yield Output(normalization_parameters, output_name="fp_normalization_parameters")


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="fingerprint_fitting",
)
def fp_embeddings_train(
    fp_bscans_normalized_train: list[BScan],
    fp_model: BaseAutoEncoder,
) -> list[Embedding]:
    """Asset to create embeddings from sampled EMAT sensor data."""

    bscans_channeled = fp_model.channel_bscans(fp_bscans_normalized_train)

    embeddings = fp_model.embed_bscans(bscans_channeled)

    return embeddings


@asset(required_resource_keys={"output_storage"}, group_name="fingerprint_fitting")
def fp_postprocessing_parameters(
    context: AssetExecutionContext,
    fp_embeddings_train: list[Embedding],
    fp_model: BaseAutoEncoder,
    config: PostprocessingConfig,
):
    """Asset to calculate postprocessing parameters from EMAT sensor data."""

    if fp_model.postprocessing_parameters is None or config.reset_parameters:
        postprocessing_parameters = PostprocessingParameters(dims_to_keep=config.dims_to_keep)
    else:
        postprocessing_parameters = fp_model.postprocessing_parameters

    if not config.fit_postprocessing:
        context.log.info(
            "Skipping postprocessing parameter fitting as fit_postprocessing is set to False.",
        )
        return postprocessing_parameters

    postprocessing_parameters.update(
        embeddings=fp_embeddings_train,
        logger=context.log,
    )

    max_dims = len(postprocessing_parameters.embedding_list)
    if config.dims_to_keep > max_dims:
        raise Exception(
            f"Numbers of requested PCA dimensions greater than training samples. "
            f"Got dims_to_keep: {config.dims_to_keep} and n_samples: {max_dims}. "
            f"Try executing job 'postprocessing_train' with more than {config.dims_to_keep} "
            f"training samples.",
        )

    return postprocessing_parameters


@asset(required_resource_keys={"mlflow_resource"}, group_name="fingerprint_model")
def fp_model_logged(  # noqa: PLR0913
    context: AssetExecutionContext,
    fp_bscans_cleaned: list[BScan],
    fp_normalization_parameters: NormalizationParameters,
    fp_model: BaseAutoEncoder,
    fp_postprocessing_parameters: PostprocessingParameters,
    fp_bscan_cleaning_dict: dict,
    fp_bscan_sampling_dict: dict,
    fp_bscan_loading_dict: dict,
):
    """Asset to save the encoder."""

    fp_model.normalization_parameters = fp_normalization_parameters
    fp_model.postprocessing_parameters = fp_postprocessing_parameters
    fp_model.sampling = fp_bscan_sampling_dict
    fp_model.cleaning = fp_bscan_cleaning_dict
    fp_model.emat_loading = fp_bscan_loading_dict
    run_id = context.resources.mlflow_resource.mlflow_run_id

    log_abstract_model(
        model=fp_model,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)

    log_sensor_data(input_list=fp_bscans_cleaned)
    fp_model.log_model()
