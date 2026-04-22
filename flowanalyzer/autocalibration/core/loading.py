"""Module for loading embeddings for autocalibration."""

import bisect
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
    if not loading_config.add_openmeteo_temperature and loading_config.add_temperature_to_embedding:
        logger.warning(
            "add_temperature_to_embedding is set to True, but add_openmeteo_temperature is False. "
            "Temperature data will not be added to embeddings."
        )

    if loading_config.add_human_generated_features:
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
                add_temperature_to_embedding=loading_config.add_temperature_to_embedding,
                logger=logger,
            )

        if loading_config.add_human_generated_features:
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


def filter_embedding_files_with_references(  # noqa C901
    embedding_files: list[EmatSensorDataFile],
    flow_data: dict[str, list[object]],
    time_threshold_seconds: float = 20 * 60,
    logger: logging.Logger | None = None,
) -> list[EmatSensorDataFile]:
    """
    Filter embedding files based on their proximity to reference data points.
    This function checks the timestamps of the embedding files against the timestamps of the
        reference data points. Only embedding files that are within the specified time threshold of
        any reference data point are retained.

    Args:
        embedding_files (list[EmatSensorDataFile]): List of embedding files to filter.
        flow_data (dict[str, list[object]]): Dictionary containing flow data for different phases
        time_threshold_seconds (float): Maximum allowed time difference between embedding and
            reference data.
        logger (logging.Logger): Logger for logging messages.

    Returns:
        list[EmatSensorDataFile]: Filtered list of embedding files that are close to reference data
            points.
    """
    # Extract all reference timestamps across all phases
    all_reference_timestamps = set()
    for phase_flow_data in flow_data.values():
        for flow_point in phase_flow_data:
            all_reference_timestamps.add(flow_point.timestamp)

    if not all_reference_timestamps:
        if logger:
            logger.warning("No reference data found. Returning empty results.")
        return []

    # Sort reference timestamps for efficient searching
    sorted_ref_timestamps = sorted(all_reference_timestamps)

    # Filter embedding files based on proximity to reference data
    filtered_embedding_files = []
    for embedding_file in embedding_files:
        embedding_timestamp = embedding_file.unix_timestamp
        if embedding_timestamp is None:
            if logger:
                logger.warning(
                    f"Skipping embedding file with missing unix_timestamp: {embedding_file}"
                )
            continue

        # Use binary search to find the insertion point for efficient lookup
        idx = bisect.bisect_left(sorted_ref_timestamps, embedding_timestamp)

        # Check the closest reference timestamps (at most 2 candidates)
        candidates = []
        if idx < len(sorted_ref_timestamps):
            candidates.append(sorted_ref_timestamps[idx])
        if idx > 0:
            candidates.append(sorted_ref_timestamps[idx - 1])

        # Find minimum time difference from the candidates
        if candidates:
            min_time_diff = min(abs(embedding_timestamp - ref_ts) for ref_ts in candidates)

            if min_time_diff <= time_threshold_seconds:
                filtered_embedding_files.append(embedding_file)
    return filtered_embedding_files
