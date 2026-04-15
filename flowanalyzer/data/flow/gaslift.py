"""This module contains functions to load and save gaslift data (raw and cleaned)."""

import logging
from pathlib import Path

import polars as pl

from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.core.schema import TIME_COLUMN, UNIX_TIME_COLUMN


def save_gaslift_data(
    data_storage: DataStorage,
    gaslift_data: pl.DataFrame,
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    sub_directory: str | Path = "",
    job_name: str | Path = "",
):
    """
    Store DataFrame as files in local or Azure Blob Storage, grouped by day.
    One file per day containing all data for that day.
    Output naming convention: "gaslift_{YYYY-MM-DD}{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        gaslift_data (pl.DataFrame): DataFrame containing gaslift data to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger | None): Logger for logging information.
        sub_directory (str | Path): Subdirectory for saving files.
        job_name (str | Path): Job name or path prefix for saving files.
    """
    if gaslift_data.is_empty():
        if logger:
            logger.warning("Gaslift data is empty. No file will be saved.")
        return

    # Extract date from timestamp column - TIME_COLUMN is already datetime
    data_with_date = gaslift_data.with_columns(pl.col(TIME_COLUMN).dt.date().alias("date"))

    # Group by date and save each day's data to a separate file
    for (date_value,), day_data_ in data_with_date.group_by("date", maintain_order=True):
        # Remove the temporary 'date' column
        day_data = day_data_.drop("date")
        subset = [col for col in day_data.columns if col not in [TIME_COLUMN, UNIX_TIME_COLUMN]]
        day_data = day_data.filter(pl.any_horizontal(pl.col(subset).is_not_null()))
        # Also drop rows where TIME_COLUMN itself is null
        day_data = day_data.drop_nulls(subset=[TIME_COLUMN])

        # Format date as YYYY-MM-DD
        date_str = date_value.isoformat()
        if not day_data.is_empty():
            file_path = Path(
                job_name,
                sub_directory,
                f"gaslift_{date_str}.{file_extension}",
            )

            with data_storage.open_write_stream(file_path) as file:
                # Save DataFrame to the specified format
                ext = file_extension.lower().lstrip(".")
                if ext == "csv":
                    day_data.write_csv(file)
                elif ext == "parquet":
                    day_data.write_parquet(file)
                else:
                    raise ValueError(f"Unsupported file extension: {file_extension}")

            if logger:
                logger.info(f"Gaslift data saved to {file_path}")
