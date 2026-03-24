"""This module contains functions to load and save gaslift data (raw and cleaned)."""

import logging
from pathlib import Path

import pandas as pd

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.core.schema import TIME_COLUMN
from flowanalyzer.utils.tabularutils import (
    get_time_range_tag,
)


def save_gaslift_data(
    data_storage: DataStorage,
    gaslift_data: pd.DataFrame,
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    sub_directory: str | Path = "",
    job_name: str | Path = "",
):
    """
    Store a DataFrame as a Parquet file in local or Azure Blob Storage.
    Output naming convention: "{well_name}_{time[optional]}.{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        gaslift_data (pd.DataFrame): DataFrame containing gaslift data to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger): Logger for logging information.
        job_name (str | Path): Job name or path prefix for saving files.
    """

    if gaslift_data.empty:
        logger.warning("Gaslift data is empty. No file will be saved.")
    else:
        time_range_tag = get_time_range_tag(gaslift_data[TIME_COLUMN])
        file_path = Path(
            *[
                job_name,
                sub_directory,
                f"gaslift_{time_range_tag}.{file_extension}",
            ],
        )

        with data_storage.open_write_stream(file_path) as file:
            # Save DataFrame to the specified format
            ext = file_extension.lower().lstrip(".")
            if ext == "csv":
                gaslift_data.to_csv(file, index=False)
            elif ext == "parquet":
                gaslift_data.to_parquet(file, index=False)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")

        logger.info(f"Gaslift data saved to {file_path}")
