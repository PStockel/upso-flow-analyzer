"""Assets specific for fingerprint inference"""

from dagster import AssetExecutionContext, asset

from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.embedding import save_embeddings_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.fingerprint.configs import FingerprintProcessingConfig
from flowanalyzer.fingerprint.ops.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.ops.normalization import (
    NormalizationParameters,
    normalize_emat_sensor_data,
)
from flowanalyzer.fingerprint.ops.postprocessing import (
    EmbeddingPostprocessionParameters,
    reduce_embeddings,
)
from flowanalyzer.fingerprint.ops.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.utils.ioutils import check_batch_size
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


@asset(
    required_resource_keys={
        "output_storage",
        "mlflow_resource",
        "input_storage",
        "set_configuration",
    },
    group_name="fingerprints",
)
def fp_fingerprints(
    context: AssetExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder | None,
    config: FingerprintProcessingConfig,
):
    """Asset to generate fingerprints from EMAT sensor data batchwise."""
    if not context.resources.set_configuration:
        loading_config = load_config_from_run(
            run_id=fp_model.run_id,
            config_class=LoadMeasurementsConfig,
            subdir="",
            logger=context.log,
        )
        cleaning_config = load_config_from_run(
            run_id=fp_model.run_id,
            config_class=CleaningConfig,
            subdir="",
            logger=context.log,
        )
        sampling_config = load_config_from_run(
            run_id=fp_model.run_id,
            config_class=SamplingConfig,
            subdir="",
            logger=context.log,
        )

        batch_size = check_batch_size(
            sensor_files=sensor_files,
            measurements_to_load=loading_config.measurements_to_load,
            batch_size_in=config.batch_size,
            logger=context.log,
            cleaned=False,
        )

        batch_list = [
            sensor_files[i : i + batch_size] for i in range(0, len(sensor_files), batch_size)
        ]
        for batch_index, batch_files in enumerate(batch_list):
            context.log.info(f"Processing batch {batch_index + 1} of {len(batch_list)}")

            bscans_loaded = load_bscans_from_file_list(
                sensor_files=batch_files,
                measurements_to_load=loading_config.measurements_to_load,
                logger=context.log,
            )
            bscans_cleaned = clean_emat_sensor_data(
                logger=context.log,
                bscans=bscans_loaded,
                interpolate=cleaning_config.interpolate,
                interpolation_type=cleaning_config.interpolation_type,
            )
            bscans_sampled = sample_emat_sensor_data(
                bscans=bscans_cleaned,
                ascan_start=sampling_config.ascan_start,
                ascan_stop=sampling_config.ascan_stop,
                a_scan_stride=sampling_config.a_scan_stride,
                num_of_partitions=sampling_config.num_of_partitions,
            )
            bscans_normalized = normalize_emat_sensor_data(
                bscans=bscans_sampled,
                normalization_parameters=load_parameters_from_run(
                    parameters_class=NormalizationParameters,
                    run_id=fp_model.run_id,
                    subdir="",
                    logger=context.log,
                ),
                logger=context.log,
            )

            bscans_channeled = fp_model.channel_bscans(bscans_normalized)

            embeddings = fp_model.embed_bscans(bscans_channeled)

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
                    embedding_model=fp_model,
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
                    postprocessing_parameters=load_parameters_from_run(
                        parameters_class=EmbeddingPostprocessionParameters,
                        run_id=fp_model.run_id,
                        subdir="",
                        logger=context.log,
                    ),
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
                        embedding_model=fp_model,
                        postprocessed=True,
                    )

            context.log.info(f"Finished processing batch {batch_index + 1} of {len(batch_list)}")
    context.log.info("Finished processing all batches.")
