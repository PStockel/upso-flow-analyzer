"""Assets for fingerprint generation of EMAT sensor data."""

from dagster import AssetExecutionContext, AssetOut, Output, asset, multi_asset

from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.sensor.bscan import (
    BScan,
    load_bscans_from_file_list,
    save_bscans_to_hdf5,
)
from flowanalyzer.data.sensor.embedding import Embedding, save_embeddings_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import (
    CleaningConfig,
    FingerprintProcessingConfig,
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
from flowanalyzer.model.versioning import (
    log_abstract_model,
    log_dagster_run,
    log_sensor_data,
)
from flowanalyzer.utils.dagsterutils import get_tags
from flowanalyzer.utils.filenames import Jobnames
from flowanalyzer.utils.ioutils import check_batch_size


@asset(
    required_resource_keys={"mlflow_resource", "set_configuration"},
    group_name="fingerprint_model",
)
def fingerprint_model(
    context: AssetExecutionContext,
    config: ModelConfig,
) -> BaseAutoEncoder | None:
    """Asset to create embeddings from sampled EMAT sensor data."""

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
    outs={"emat_sensor_data_cleaned": AssetOut(), "cleaning_dict": AssetOut()},
)
def emat_sensor_data_cleaned(
    context: AssetExecutionContext,
    emat_sensor_data_loaded: list[BScan],
    fingerprint_model: BaseAutoEncoder,
    config: CleaningConfig,
):
    """Asset to clean EMAT sensor data."""

    if fingerprint_model.cleaning:
        cleaning_dict = fingerprint_model.cleaning
    else:
        cleaning_dict = config.model_dump()

    bscans_cleaned = clean_emat_sensor_data(
        logger=context.log,
        bscans=emat_sensor_data_loaded,
        interpolate=cleaning_dict["interpolate"],
        interpolation_type=cleaning_dict["interpolation_type"],
    )

    yield Output(bscans_cleaned, output_name="emat_sensor_data_cleaned")
    yield Output(cleaning_dict, output_name="cleaning_dict")


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="fingerprint_fitting",
    outs={"emat_sensor_data_sampled": AssetOut(), "sampling_dict": AssetOut()},
)
def emat_sensor_data_sampled(
    context: AssetExecutionContext,
    emat_sensor_data_cleaned: list[BScan],
    fingerprint_model: BaseAutoEncoder,
    config: SamplingConfig,
):
    """Asset to sample EMAT sensor data."""
    if fingerprint_model.sampling:
        sampling_dict = fingerprint_model.sampling
    else:
        sampling_dict = config.model_dump()

    bscans_sampled = sample_emat_sensor_data(
        bscans=emat_sensor_data_cleaned,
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

    yield Output(bscans_sampled, output_name="emat_sensor_data_sampled")
    yield Output(sampling_dict, output_name="sampling_dict")


@multi_asset(
    required_resource_keys={"output_storage"},
    group_name="fingerprint_fitting",
    outs={
        "emat_sensor_data_normalized_train": AssetOut(),
        "fingerprint_normalization_parameters": AssetOut(),
    },
)
def emat_sensor_data_normalization_train(
    context: AssetExecutionContext,
    emat_sensor_data_sampled: list[BScan],
    fingerprint_model: BaseAutoEncoder,
    config: NormalizationParametersConfig,
):
    """Asset to calculate normalization parameters and normalize sampled EMAT sensor data in
    fingerprint fitting pipeline."""

    if fingerprint_model.normalization_parameters is None or config.reset_parameters:
        normalization_parameters = NormalizationParameters()
    else:
        normalization_parameters = fingerprint_model.normalization_parameters

    normalization_parameters.update(
        bscans=emat_sensor_data_sampled,
        update_factor=config.update_factor,
        logger=context.log,
    )

    bscans_normalized = normalize_emat_sensor_data(
        bscans=emat_sensor_data_sampled,
        normalization_parameters=normalization_parameters,
        logger=context.log,
    )

    yield Output(bscans_normalized, output_name="emat_sensor_data_normalized_train")
    yield Output(normalization_parameters, output_name="fingerprint_normalization_parameters")


@asset(
    required_resource_keys={"output_storage", "mlflow_resource"},
    group_name="fingerprint_fitting",
)
def emat_sensor_embeddings_train(
    emat_sensor_data_normalized_train: list[BScan],
    fingerprint_model: BaseAutoEncoder,
) -> list[Embedding]:
    """Asset to create embeddings from sampled EMAT sensor data."""

    bscans_channeled = fingerprint_model.channel_bscans(emat_sensor_data_normalized_train)

    embeddings = fingerprint_model.embed_bscans(bscans_channeled)

    return embeddings


@asset(required_resource_keys={"output_storage"}, group_name="fingerprint_fitting")
def fingerprint_postprocessing_parameters(
    context: AssetExecutionContext,
    emat_sensor_embeddings_train: list[Embedding],
    fingerprint_model: BaseAutoEncoder,
    config: PostprocessingConfig,
):
    """Asset to calculate postprocessing parameters from EMAT sensor data."""

    if fingerprint_model.postprocessing_parameters is None or config.reset_parameters:
        postprocessing_parameters = PostprocessingParameters(dims_to_keep=config.dims_to_keep)
    else:
        postprocessing_parameters = fingerprint_model.postprocessing_parameters

    if not config.fit_postprocessing:
        context.log.info(
            "Skipping postprocessing parameter fitting as fit_postprocessing is set to False.",
        )
        return postprocessing_parameters

    postprocessing_parameters.update(
        embeddings=emat_sensor_embeddings_train,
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


@asset(required_resource_keys={"mlflow_resource"}, group_name="fingerprint_fitting")
def logged_fingerprint_model(  # noqa: PLR0913
    context: AssetExecutionContext,
    emat_sensor_data_cleaned: list[BScan],
    fingerprint_normalization_parameters: NormalizationParameters,
    fingerprint_model: BaseAutoEncoder,
    fingerprint_postprocessing_parameters: PostprocessingParameters,
    cleaning_dict: dict,
    sampling_dict: dict,
    emat_loading_dict: dict,
):
    """Asset to save the encoder."""

    fingerprint_model.normalization_parameters = fingerprint_normalization_parameters
    fingerprint_model.postprocessing_parameters = fingerprint_postprocessing_parameters
    fingerprint_model.sampling = sampling_dict
    fingerprint_model.cleaning = cleaning_dict
    fingerprint_model.emat_loading = emat_loading_dict
    run_id = context.resources.mlflow_resource.mlflow_run_id

    log_abstract_model(
        model=fingerprint_model,
        run_id=run_id,
        tags=get_tags(context),
    )

    log_dagster_run(context=context)

    log_sensor_data(input_list=emat_sensor_data_cleaned)
    fingerprint_model.log_model()


@asset(
    required_resource_keys={
        "output_storage",
        "mlflow_resource",
        "input_storage",
        "set_configuration",
    },
    group_name="fingerprint_inference",
)
def generated_fingerprints(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fingerprint_model: BaseAutoEncoder | None,
    config: FingerprintProcessingConfig,
):
    """Asset to generate fingerprints from EMAT sensor data batchwise."""
    if not context.resources.set_configuration:
        batch_size = check_batch_size(
            sensor_file=sensor_files[1],
            measurements_to_load=fingerprint_model.emat_loading["measurements_to_load"],
            batch_size_in=config.batch_size,
            logger=context.log,
        )

        batch_list = [
            sensor_files[i : i + batch_size] for i in range(0, len(sensor_files), batch_size)
        ]
        for batch_index, batch_files in enumerate(batch_list):
            context.log.info(f"Processing batch {batch_index + 1} of {len(batch_list)}")

            bscans_loaded = load_bscans_from_file_list(
                sensor_files=batch_files,
                measurements_to_load=fingerprint_model.emat_loading["measurements_to_load"],
                logger=context.log,
            )
            bscans_cleaned = clean_emat_sensor_data(
                logger=context.log,
                bscans=bscans_loaded,
                interpolate=fingerprint_model.cleaning["interpolate"],
                interpolation_type=fingerprint_model.cleaning["interpolation_type"],
            )
            bscans_sampled = sample_emat_sensor_data(
                bscans=bscans_cleaned,
                ascan_start=fingerprint_model.sampling["ascan_start"],
                ascan_stop=fingerprint_model.sampling["ascan_stop"],
                a_scan_stride=fingerprint_model.sampling["a_scan_stride"],
                num_of_partitions=fingerprint_model.sampling["num_of_partitions"],
            )
            bscans_normalized = normalize_emat_sensor_data(
                bscans=bscans_sampled,
                normalization_parameters=fingerprint_model.normalization_parameters,
                logger=context.log,
            )

            bscans_channeled = fingerprint_model.channel_bscans(bscans_normalized)

            embeddings = fingerprint_model.embed_bscans(bscans_channeled)

            for sensor_file in batch_files:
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
            update_processed_timestamps(
                files=batch_files,
                logger=context.log,
                job_name=context.job_name,
                output_storage=context.resources.output_storage,
            )

            if config.apply_postprocessing:
                embeddings_postprocessed = reduce_embeddings(
                    embeddings=embeddings,
                    postprocessing_parameters=fingerprint_model.postprocessing_parameters,
                    logger=context.log,
                )

                for sensor_file in batch_files:
                    embeddings_in_file = [
                        embedding
                        for embedding in embeddings_postprocessed
                        if embedding.source_file.filename == sensor_file.filename
                    ]

                    save_embeddings_to_hdf5(
                        data_storage=context.resources.output_storage,
                        logger=context.log,
                        file_embeddings=embeddings_in_file,
                        filename=sensor_file.filename,
                        run_id=context.run_id,
                        job_name=context.job_name,
                    )

            context.log.info(f"Finished processing batch {batch_index + 1} of {len(batch_list)}")
    context.log.info("Finished processing all batches.")
