"""Module for loading embeddings for autocalibration."""

import logging
from datetime import datetime

import numpy as np

from flowanalyzer.autocalibration.configs import LoadEmbeddingsConfig
from flowanalyzer.data.flow.feature import add_features_to_embeddings
from flowanalyzer.data.sensor.embedding import (
    Embedding,
    load_embeddings_from_file,
    load_model_info_from_file,
)
from flowanalyzer.data.sensor.file import EmatSensorDataFile, collect_sensor_files
from flowanalyzer.data.temperature.openmeteo_temperature import (
    add_temperature_to_embeddings,
    fetch_temperature_data_from_api,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage


def load_embeddings_from_files(
    embedding_files: list[EmatSensorDataFile],
    loading_config: LoadEmbeddingsConfig,
    datahandler_storage: DataStorage,
    logger: logging.Logger,
) -> list[Embedding]:
    """
    Load embeddings from multiple files, optionally adding temperature data and features.
    Args:
        embedding_files (list[EmatSensorDataFile]): List of EmatSensorDataFile objects
            representing the embedding files to load.
        loading_config: Configuration object with loading options.
        datahandler_storage (DataStorage): DataStorage instance for datahandler input storage.
        logger (logging.Logger): Logger instance for logging messages.
    Returns:
        list[Embedding]: List of Embedding objects loaded from the files.
        embedding_model_dict: Dictionary containing embedding model information:
    """
    embeddings = []
    if not loading_config.add_openmeteo_temperature and loading_config.include_temp_in_embedding:
        logger.warning(
            "include_temp_in_embedding is set to True, but add_openmeteo_temperature is False. "
            "Temperature data will not be added to embeddings."
        )

    if loading_config.use_features:
        start_time_str = datetime.fromtimestamp(embedding_files[0].unix_timestamp).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        stop_time_str = datetime.fromtimestamp(embedding_files[-1].unix_timestamp).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        feature_files = collect_sensor_files(
            data_storage=datahandler_storage,
            start_time=start_time_str,
            stop_time=stop_time_str,
            filter_str=embedding_files[0].filename.split("_")[0],
            file_extension=".hdf5",
            logger=logger,
        )
    if loading_config.add_openmeteo_temperature:
        try:
            temperature_data = fetch_temperature_data_from_api(
                start_time=embedding_files[0].unix_timestamp,
                stop_time=embedding_files[-1].unix_timestamp,
                latitude=loading_config.emat_sensor_latitude,
                longitude=loading_config.emat_sensor_longitude,
                logger=logger,
            )
        except Exception as e:
            logger.error("Failed to fetch temperature data from OpenMeteo API. ")
            raise e
    else:
        temperature_data = None
    for embedding_file in embedding_files:
        embeddings_in_file = load_embeddings_from_file(embedding_file=embedding_file, logger=logger)

        embedding_model_dict = load_model_info_from_file(
            embedding_file=embedding_file,
            logger=logger,
        )
        if loading_config.add_openmeteo_temperature:
            embeddings_in_file = add_temperature_to_embeddings(
                embeddings=embeddings_in_file,
                temperature_data=temperature_data,
                include_in_embedding=loading_config.include_temp_in_embedding,
                logger=logger,
            )

        if loading_config.use_features:
            try:
                embeddings_extended = add_features_to_embeddings(
                    embeddings_in_file=embeddings_in_file,
                    embedding_file=embedding_file,
                    feature_files=feature_files,
                    feature_selection=loading_config.feature_selection,
                    logger=logger,
                )
                embeddings.extend(embeddings_extended)
            except FileNotFoundError as e:
                logger.warning(f"No features found for file {embedding_file.filename}: {e}")
                continue
        else:
            for embedding in embeddings_in_file:
                embedding.embedding_data = np.array(embedding.embedding_data).reshape(-1)
                embeddings.append(embedding)
    return embeddings, embedding_model_dict
