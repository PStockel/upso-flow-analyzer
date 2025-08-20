"""Assets for fingerprint generation of EMAT sensor data."""

from dagster import AssetExecutionContext, asset

from flowanalyzer.data.sensor.embedding import Embedding, save_embeddings_to_hdf5
from flowanalyzer.fingerprint.configs import (
    ModelConfig,
    ModelTrainConfig,
    PostprocessingConfig,
)
from flowanalyzer.fingerprint.ops.postprocessing import (
    PostprocessingParameters,
    reduce_embeddings,
)
from flowanalyzer.model.baseautoencoder import BaseAutoEncoder
from flowanalyzer.model.utils import get_encoder_from_type
from flowanalyzer.utils.filenames import Jobnames


@asset(required_resource_keys={"model_storage"}, group_name="encoder_train")
def encoder_training(
    context: AssetExecutionContext,
    emat_sensor_data_normalized,
    config: ModelTrainConfig,
) -> BaseAutoEncoder:
    """Asset to load the encoder."""

    encoder = get_encoder_from_type(
        model_storage=context.resources.model_storage,
        encoder_id=config.model_id,
        encoder_type=config.model_type,
        **config.model_params,
    )

    bscans_channeled = encoder.channel_bscans(bscans=emat_sensor_data_normalized)

    encoder.train(
        bscans=bscans_channeled,
        epochs=config.epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
    )

    return encoder


@asset(required_resource_keys={"output_storage", "model_storage"}, group_name="encoder_inference")
def emat_sensor_embeddings(
    context: AssetExecutionContext,
    emat_sensor_data_normalized,
    emat_sensor_files,
    config: ModelConfig,
) -> list[Embedding]:
    """Asset to create embeddings from sampled EMAT sensor data."""

    encoder = get_encoder_from_type(
        encoder_id=config.model_id,
        encoder_type=config.model_type,
        model_storage=context.resources.model_storage,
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
        if context.job_name == Jobnames.inference:
            save_embeddings_to_hdf5(
                logger=context.log,
                data_storage=context.resources.output_storage,
                file_embeddings=embeddings_in_file,
                filename=sensor_file.filename,
                run_id=context.run_id,
                job_name=context.job_name,
                postprocessed=False,
            )

    return embeddings


@asset(required_resource_keys={"output_storage"}, group_name="postprocessing_inference")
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


@asset(required_resource_keys={"output_storage"}, group_name="postprocessing_train")
def postprocessing_parameters(
    context: AssetExecutionContext,
    emat_sensor_embeddings,
    config: PostprocessingConfig,
):
    """Asset to postprocess embeddings from EMAT sensor data."""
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
        embeddings=emat_sensor_embeddings,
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
