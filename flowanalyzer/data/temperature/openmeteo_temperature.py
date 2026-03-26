"""Module for loading and processing temperature data from Open-Meteo API."""

from datetime import datetime
from logging import Logger

import numpy as np
import polars as pl
import requests

from flowanalyzer.data.sensor.bscan import BScan
from flowanalyzer.data.sensor.embedding import Embedding


def fetch_temperature_data_from_api(
    start_time: float,
    stop_time: float,
    latitude: float,
    longitude: float,
    logger: Logger | None = None,
) -> pl.DataFrame:
    """Fetch temperature data from the Open-Meteo archive API.

    Args:
        start_time (int): Start time in unix timestamp.
        stop_time (int): Stop time in unix timestamp.
        latitude (float): Latitude of the location.
        longitude (float): Longitude of the location.
        logger (Logger | None, optional): Logger for logging messages. Defaults to None.
    Returns:
        pd.DataFrame: DataFrame containing the temperature data
    """

    base_url = "https://archive-api.open-meteo.com/v1/archive"
    start_date = datetime.fromtimestamp(start_time - 3600).strftime("%Y-%m-%d")
    stop_date = datetime.fromtimestamp(stop_time + 3600).strftime("%Y-%m-%d")

    url = (
        f"{base_url}?latitude={latitude}&longitude={longitude}"
        f"&start_date={start_date}&end_date={stop_date}&hourly=temperature_2m"
    )

    if logger:
        logger.info(f"Loading temperature data from {url}")
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        hourly = data["hourly"]
        frame = pl.DataFrame(hourly)

        datetime_format = "%Y-%m-%dT%H:%M"
        frame = frame.rename({"temperature_2m": "temperature"})

        # Convert temperature to numeric (cast to Float64)
        frame = frame.with_columns(pl.col("temperature").cast(pl.Float64, strict=False))

        # Convert time to datetime
        frame = frame.with_columns(
            pl.col("time").str.strptime(pl.Datetime, format=datetime_format, strict=False)
        )

        # Drop rows where time is null
        frame = frame.drop_nulls(subset=["time"])

        # Drop duplicates based on time column
        frame = frame.unique(subset=["time"], keep="first")

        # Calculate unix_timestamp
        frame = frame.with_columns(pl.col("time").dt.epoch(time_unit="s").alias("unix_timestamp"))

        # Sort by unix_timestamp
        frame = frame.sort("unix_timestamp")

        if logger:
            logger.info(
                f"Loaded {len(frame)} temperature data points from {start_date} to {stop_date}"
            )

        if frame["unix_timestamp"].min() > start_time or frame["unix_timestamp"].max() < stop_time:
            err_msg = (
                "Temperature data does not cover the full requested time range. "
                f"Requested: {start_time} to {stop_time}, "
                f"Available: {frame['unix_timestamp'].min()} "
                f"to {frame['unix_timestamp'].max()}"
            )
            if logger:
                logger.error(err_msg)
            raise ValueError(err_msg)
    except Exception as e:
        error_msg = f"Failed to load temperature data: {e}"
        if logger:
            logger.error(error_msg)
        raise Exception(error_msg)

    return frame


def add_temperature_to_bscans(
    bscans: list[BScan], temperature_data: pl.DataFrame, logger: Logger | None = None
) -> list[BScan]:
    """Add temperature data to BScans based on their timestamps.

    Args:
        bscans (list[BScan]): List of BScans to add temperature data to.
        temperature_data (pd.DataFrame): DataFrame containing the temperature data.
        logger (Logger | None, optional): Logger for logging messages. Defaults to None.

    Returns:
        list[BScan]: List of BScans with added temperature data.
    """
    if temperature_data is None or temperature_data.is_empty():
        if logger:
            logger.warning("No temperature data available to add to BScans.")
        return bscans

    temp_timestamps = temperature_data["unix_timestamp"].to_numpy()
    temp_values = temperature_data["temperature"].to_numpy()

    for bscan in bscans:
        bscan.temperature = np.interp(bscan.timestamp, temp_timestamps, temp_values)
    return bscans


def add_temperature_to_embeddings(
    embeddings: list[Embedding],
    temperature_data: pl.DataFrame,
    include_in_embedding: bool = False,
    logger: Logger | None = None,
) -> list[Embedding]:
    """Add temperature data to Embeddings based on their timestamps.

    Args:
        embeddings (list[Embedding]): List of Embeddings to add temperature data to.
        temperature_data (pd.DataFrame): DataFrame containing the temperature data.
        include_in_embedding (bool, optional): Whether to include temperature in embedding data.
                                                Defaults to False.
        logger (Optional[Logger], optional): Logger for logging messages. Defaults to None.

    Returns:
        list[Embedding]: List of Embeddings with added temperature data.
    """
    if temperature_data is None or temperature_data.is_empty():
        if logger:
            logger.warning("No temperature data available to add to embeddings.")
        return embeddings

    temp_timestamps = temperature_data["unix_timestamp"].to_numpy()
    temp_values = temperature_data["temperature"].to_numpy()

    for embedding in embeddings:
        embedding.temperature = np.interp(embedding.timestamp, temp_timestamps, temp_values)
        if include_in_embedding:
            # Flatten embedding_data to 1D before appending temperature.
            # This ensures the resulting array is 1D, but may change the original shape.
            embedding.embedding_data = np.append(
                embedding.embedding_data.reshape(-1), embedding.temperature
            )
    return embeddings
