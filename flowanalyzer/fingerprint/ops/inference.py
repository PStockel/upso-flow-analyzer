"""Ops for fingerprint inference pipeline.

This module contains op definitions for running fingerprint inference on EMAT sensor data:
- Loading fingerprint models from MLflow
- Computing embeddings/fingerprints from sensor files
- Saving embeddings to HDF5 storage
"""

from dagster import OpExecutionContext, op
from flowanalyzer.automation.utils import update_processed_timestamps
from flowanalyzer.data.configs import CleaningConfig, LoadMeasurementsConfig, SamplingConfig
from flowanalyzer.data.sensor.bscan import load_bscans_from_file_list
from flowanalyzer.data.sensor.embedding import save_embeddings_to_hdf5
from flowanalyzer.data.sensor.file import EmatSensorDataFile
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.fingerprint.configs import FingerprintProcessingConfig
from flowanalyzer.fingerprint.core.cleaning import clean_emat_sensor_data
from flowanalyzer.fingerprint.core.normalization import BscanNormalizationParams
from flowanalyzer.fingerprint.core.sampling import sample_emat_sensor_data
from flowanalyzer.model.fingerprint.baseautoencoder import BaseAutoEncoder
from flowanalyzer.utils.ioutils import check_batch_size_for_file
from flowanalyzer.versioning.utils import load_config_from_run, load_parameters_from_run


@op(
    required_resource_keys={
        "output_storage",
        "mlflow_resource",
        "set_configuration",
    }
)
def compute_fingerprints_op(
    context: OpExecutionContext,
    sensor_files: list[EmatSensorDataFile],
    fp_model: BaseAutoEncoder | None,
    config: FingerprintProcessingConfig,
) -> None:
    """Generate fingerprints from EMAT sensor data in batches.

    Processes sensor files in batches to generate embeddings/fingerprints:
    1. Loads preprocessing configs from the model's MLflow run
    2. Processes sensor data in batches (loading, cleaning, sampling, normalization)
    3. Generates embeddings using the fingerprint model
    4. Saves embeddings to HDF5 files in output storage
    5. Updates processed timestamps to avoid reprocessing

    Args:
        context: Dagster op execution context providing resources and logging.
        sensor_files: List of EMAT sensor data files to process.
        fp_model: Loaded fingerprint model for embedding generation.
        config: Configuration for batch processing.

    Returns:
        None. Results are saved to output storage as HDF5 files.

    Note:
        This op skips processing when set_configuration=True (configuration-only mode).
    """
    if context.resources.set_configuration:
        context.log.info("Skipping fingerprint computation (configuration mode)")

    else:
        # Load preprocessing configs from the model's training run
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

        # Determine batch size based on available memory and file size
        batch_size = check_batch_size_for_file(
            sensor_files=sensor_files,
            measurements_to_load=loading_config.measurements_to_load,
            batch_size_in=config.batch_size,
            logger=context.log,
            cleaned=False,
        )

        # Load normalization parameters from the model's run
        normalization_parameters: BscanNormalizationParams = load_parameters_from_run(
            parameters_class=BscanNormalizationParams,
            run_id=fp_model.run_id,
            subdir="",
            logger=context.log,
        )

        # Split sensor files into batches for processing
        batch_list = [
            sensor_files[i : i + batch_size] for i in range(0, len(sensor_files), batch_size)
        ]

        # Process each batch
        for batch_index, batch_files in enumerate(batch_list):
            context.log.info(f"Processing batch {batch_index + 1} of {len(batch_list)}")

            # Load, clean, and sample bscans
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

            # Normalize and generate embeddings
            bscans_normalized = normalization_parameters.apply(
                data=bscans_sampled,
                logger=context.log,
            )
            bscans_channeled = fp_model.channel_bscans(bscans_normalized)
            embeddings = fp_model.embed_bscans(bscans_channeled)

            # Save embeddings for each file in the batch
            output_storage: DataStorage = context.resources.output_storage
            for sensor_file in batch_files:
                embeddings_in_file = [
                    embedding
                    for embedding in embeddings
                    if embedding.source_file.filename == sensor_file.filename
                ]

                save_embeddings_to_hdf5(
                    logger=context.log,
                    data_storage=output_storage,
                    file_embeddings=embeddings_in_file,
                    filename=sensor_file.filename,
                    run_id=context.run_id,
                    job_name=context.job_def.name,
                    embedding_model=fp_model,
                    postprocessed=False,
                )

            # Update processed timestamps to avoid reprocessing
            update_processed_timestamps(
                files=batch_files,
                logger=context.log,
                job_name=context.job_def.name,
                output_storage=output_storage,
            )

            context.log.info(f"Finished processing batch {batch_index + 1} of {len(batch_list)}")

        context.log.info("Finished processing all batches.")
