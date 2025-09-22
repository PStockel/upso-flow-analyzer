"""Assets for fingerprint generation of EMAT sensor data."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.automation.scheduling import update_processed_files
from flowanalyzer.data.sensor.bscan import (
    BScan,
    save_bscans_to_hdf5,
)
from flowanalyzer.data.sensor.embedding import Embedding, save_embeddings_to_hdf5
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
from flowanalyzer.fingerprint.ops.postprocessing import (
    PostprocessingParameters,
    reduce_embeddings,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import get_model_from_class
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Jobnames


@asset(group_name="fingerprint_preprocessing")
def emat_sensor_data_cleaned(
    context: AssetExecutionContext,
    emat_sensor_data_loaded: list[BScan],
    config: CleaningConfig,
) -> list[BScan]:
    """Asset to clean EMAT sensor data."""

    bscans_cleaned = clean_emat_sensor_data(
        logger=context.log,
        bscans=emat_sensor_data_loaded,
        interpolate=config.interpolate,
        interpolation_type=config.interpolation_type,
    )

    return bscans_cleaned


@asset(required_resource_keys={"output_storage"}, group_name="fingerprint_preprocessing")
def emat_sensor_data_sampled(
    context: AssetExecutionContext,
    emat_sensor_data_cleaned: list[BScan],
    config: SamplingConfig,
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
            subdir=context.job_name,
        )

    return bscans_sampled


@asset(required_resource_keys={"output_storage"}, group_name="fingerprint_inference")
def emat_sensor_data_normalized(
    context: AssetExecutionContext, emat_sensor_data_sampled
) -> list[BScan]:
    """Asset to normalize sampled EMAT sensor data in inference."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
    )

    bscans_normalized = normalize_emat_sensor_data(
        bscans=emat_sensor_data_sampled,
        normalization_parameters=normalization_parameters,
        logger=context.log,
    )

    return bscans_normalized


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="fingerprint_fitting",
    outs={
        "emat_sensor_data_normalized_train": AssetOut(),
        "normalization_parameters": AssetOut(),
    },
)
def emat_sensor_data_normalization_train(
    context: AssetExecutionContext, emat_sensor_data_sampled, config: NormalizationParametersConfig
):
    """Asset to calculate normalization parameters and normalize sampled EMAT sensor data in
    fingerprint fitting pipeline."""

    normalization_parameters = NormalizationParameters.load(
        data_storage=context.resources.output_storage,
        subdir=context.job_name,
        logger=context.log,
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

    bscans_normalized = normalize_emat_sensor_data(
        bscans=emat_sensor_data_sampled,
        normalization_parameters=normalization_parameters,
        logger=context.log,
    )

    yield Output(bscans_normalized, output_name="emat_sensor_data_normalized_train")
    yield Output(normalization_parameters, output_name="normalization_parameters")


@multi_asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="fingerprint_fitting",
    outs={
        "emat_sensor_embeddings_train": AssetOut(),
        "encoder": AssetOut(),
    },
)
def embedding_model_train(
    context: AssetExecutionContext,
    emat_sensor_data_normalized_train,
    config: ModelConfig,
):
    """Asset to load embedding backbone model and to create embeddings from sampled EMAT sensor
    data."""

    context.log.info(
        f"Loading model {config.model_name} of class {config.model_class} with id {config.model_id}"
    )
    context.log.info(f"Loading model from {context.resources.mlflow_resource}")

    encoder = get_model_from_class(
        mlflow_resource=context.resources.mlflow_resource,
        model_name=config.model_name,
        model_class=config.model_class,
        model_id=config.model_id,
        version=config.version,
        **config.model_params,
    )

    bscans_channeled = encoder.channel_bscans(emat_sensor_data_normalized_train)

    embeddings = encoder.embed_bscans(bscans_channeled)

    yield Output(embeddings, output_name="emat_sensor_embeddings_train")
    yield Output(encoder, output_name="encoder")


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="fingerprint_inference",
)
def emat_sensor_embeddings(
    context: AssetExecutionContext,
    emat_sensor_data_normalized,
    emat_sensor_files,
    config: ModelConfig,
) -> list[Embedding]:
    """Asset to create embeddings from sampled EMAT sensor data."""

    encoder = get_model_from_class(
        mlflow_resource=context.resources.mlflow_resource,
        model_name=config.model_name,
        model_class=config.model_class,
        model_id=config.model_id,
        version=config.version,
        **config.model_params,
    )

    bscans_channeled = encoder.channel_bscans(emat_sensor_data_normalized)

    embeddings = encoder.embed_bscans(bscans_channeled)

    for sensor_file in emat_sensor_files:
        embeddings_in_file = [
            embedding
            for embedding in embeddings
            if embedding.source_file.filename == sensor_file.filename
        ]

        save_embeddings_to_hdf5(
            logger=context.log,
            data_storage=context.resources.output_storage,
            file_embeddings=embeddings_in_file,
            filename=sensor_file.filename,
            run_id=context.run_id,
            job_name=context.job_name,
            postprocessed=False,
        )
    update_processed_files(context, emat_sensor_files)

    return embeddings


@asset(required_resource_keys={"output_storage"}, group_name="fingerprint_inference")
def emat_sensor_embeddings_postprocessed(
    context: AssetExecutionContext,
    emat_sensor_embeddings,
    emat_sensor_files,
    config: PostprocessingConfig,
) -> list[Embedding]:
    """Asset to postprocess embeddings from EMAT sensor data."""
    output_storage = context.resources.output_storage

    postprocessing_parameters = PostprocessingParameters.load(
        data_storage=output_storage,
        subdir=Jobnames.postprocessing_train,
        logger=context.log,
    )

    dims_to_keep = config.dims_to_keep
    max_dims = len(postprocessing_parameters.embedding_list)

    if dims_to_keep > max_dims:
        raise Exception(
            f"Numbers of requested PCA dimensions greater than training samples. "
            f"Got dims_to_keep: {dims_to_keep} and n_samples: {max_dims}. "
            f"Try executing job 'postprocessing_train' with more than {dims_to_keep} "
            f"training samples.",
        )

    embeddings_postprocessed = reduce_embeddings(
        embeddings=emat_sensor_embeddings,
        pca=postprocessing_parameters.pca,
        dims_to_keep=dims_to_keep,
        logger=context.log,
    )

    for sensor_file in emat_sensor_files:
        embeddings_in_file = [
            embedding
            for embedding in embeddings_postprocessed
            if embedding.source_file.filename == sensor_file.filename
        ]

        save_embeddings_to_hdf5(
            data_storage=output_storage,
            logger=context.log,
            file_embeddings=embeddings_in_file,
            filename=sensor_file.filename,
            run_id=context.run_id,
            job_name=context.job_name,
        )

    return embeddings_postprocessed


@asset(required_resource_keys={"output_storage"}, group_name="fingerprint_fitting")
def postprocessing_parameters(
    context: AssetExecutionContext,
    emat_sensor_embeddings_train,
    config: PostprocessingConfig,
):
    """Asset to calculate postprocessing parameters from EMAT sensor data."""
    output_storage = context.resources.output_storage
    postprocessing_parameters = PostprocessingParameters.load(
        data_storage=output_storage,
        subdir=context.job_name,
        logger=context.log,
    )
    if config.reset_parameters:
        postprocessing_parameters.reset(
            data_storage=output_storage,
            subdir=context.job_name,
            logger=context.log,
        )

    postprocessing_parameters.update(
        data_storage=output_storage,
        subdir=context.job_name,
        embeddings=emat_sensor_embeddings_train,
        logger=context.log,
    )

    return postprocessing_parameters


# TODO: log input bscans
@asset(required_resource_keys={"mlflow_resource"}, group_name="fingerprint_fitting")
def logged_fingerprint_model(
    context: AssetExecutionContext,
    normalization_parameters: NormalizationParameters,
    encoder: BaseAutoEncoder,
    postprocessing_parameters: PostprocessingParameters,
):
    """Asset to save the encoder."""

    encoder.normalization = normalization_parameters
    encoder.postprocessing = postprocessing_parameters
    encoder.sampling = context.run_config["ops"]["emat_sensor_data_sampled"]["config"]
    encoder.cleaning = context.run_config["ops"]["emat_sensor_data_cleaned"]["config"]
    with encoder.log_training(
        mlflow_resource=context.resources.mlflow_resource,
        params=encoder._to_params_dict(),
        tags=get_tags(context),
    ) as run:
        encoder.model_id = run.info.run_id
        encoder.log_model(
            mlflow_resource=context.resources.mlflow_resource,
        )
