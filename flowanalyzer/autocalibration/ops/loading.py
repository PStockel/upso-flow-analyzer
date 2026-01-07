"""Module for loading embeddings for autocalibration."""

import logging

import numpy as np

from flowanalyzer.autocalibration.configs import LoadEmbeddingsConfig
from flowanalyzer.data.file import DataFile
from flowanalyzer.data.sensor.embedding import Embedding, load_embeddings_from_file_with_model_info
from flowanalyzer.data.temperature.openmeteo_temperature import (
    add_temperature_to_embeddings,
    fetch_temperature_data_from_api,
)
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.features.ops.feature import add_features_to_embeddings


def load_embeddings_from_files(
    embedding_files: list[DataFile],
    loading_config: LoadEmbeddingsConfig,
    data_storage: DataStorage,
    logger: logging.Logger,
) -> list[Embedding]:
    """
    Load embeddings from multiple files, optionally adding temperature data and features.
    Args:
        embedding_files (list[DataFile]): List of DataFile objects representing the embedding files
            to load.
        loading_config: Configuration object with loading options.
        data_storage (DataStorage): DataStorage instance to read the files.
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
        embeddings_in_file, embedding_model_dict = load_embeddings_from_file_with_model_info(
            data_storage=data_storage,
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
                    data_storage=data_storage,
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
