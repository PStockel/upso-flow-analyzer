"""This module contains functions to load gaslift data (raw) from tabular reference files."""

import logging
from collections import defaultdict
from pathlib import Path
from typing import BinaryIO

import polars as pl

from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.data.flow.file import collect_process_data_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.reference.configs import LoadRawProcessDataConfig
from flowanalyzer.reference.core.field import FieldMapping
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.tabularutils import get_time_range_tag, load_tabular_file


def load_cleaned_gaslift_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
    sub_directory: str | Path = "",
    logger: logging.Logger | None = None,
) -> dict[str, tuple[pl.Series, pl.Series]]:
    """
    Load the gaslift data from a files that were preprocessed by the gaslift pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.

    Returns:
        dict[str, tuple[pl.Series, pl.Series]]: Dictionary containing (timestamps, values)
        for each gaslift attribute.
    """

    gaslift_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=file_extension,
        logger=logger,
    )

    gaslift_data = get_gaslift_data_in_timerange(
        data_storage=data_storage,
        gaslift_files=gaslift_files,
        time_of_first_measurement=time_of_first_measurement,
        time_of_last_measurement=time_of_last_measurement,
        file_extension=file_extension,
    )

    return gaslift_data


def get_gaslift_data_in_timerange(
    data_storage: DataStorage,
    gaslift_files: list[DataFile],
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
) -> dict[str, tuple[pl.Series, pl.Series]]:
    """
    Load and aggregate cleaned gaslift data from multiple files within the specified time range.
    Args:
        data_storage (DataStorage): The data storage for reference files.
        gaslift_files (list[DataFile]): The list of gaslift data files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
    Returns:
        dict[str, tuple[pl.Series, pl.Series]]: A dictionary where keys are attribute names
        and values are tuples of (timestamps, values) as pl.Series.
    """
    aggregated_dict = defaultdict(list)
    for gaslift_file in gaslift_files:
        with data_storage.get(gaslift_file.filepath) as file:
            gaslift_dict = read_gaslift_as_series(
                file=file,
                time_of_first_measurement=time_of_first_measurement,
                time_of_last_measurement=time_of_last_measurement,
                file_extension=file_extension,
            )

        for attr, (times, values) in gaslift_dict.items():
            aggregated_dict[attr].append((times, values))

    gaslift_data = {}
    for attr, series_list in aggregated_dict.items():
        df = pl.concat(
            [pl.DataFrame({"unix_timestamp": t, "value": v}) for t, v in series_list],
            rechunk=True,
        )
        df = df.sort("unix_timestamp")
        df = df.unique(subset="unix_timestamp", keep="last", maintain_order=True)

        gaslift_data[attr] = (
            df["unix_timestamp"],
            df["value"],
        )

    return gaslift_data


def read_gaslift_as_series(
    file: BinaryIO,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    time_col: str = "unix_timestamp",
    file_extension: str = "csv",
) -> dict[str, tuple[pl.Series, pl.Series]]:
    """
    Read single gaslift CSV or parquet file and return data as a dict of pl.Series
    within the specified time range.
    Args:
        file (BinaryIO): The CSV or parquet file object to read.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        time_col (str): The name of the time column in the CSV or parquet file.
        file_extension (str): The file extension indicating the file type ("csv" or "parquet").

    Returns:
        dict[str, tuple[pl.Series, pl.Series]]: A dictionary where keys are attribute names
        and values are tuples of (timestamps, values) as pl.Series.

    Raises:
        ValueError: If the file extension is not supported or if the time column is missing.
    """
    if file_extension in {"csv", ".csv"}:
        gaslift_df = pl.read_csv(file)
    elif file_extension in {"parquet", ".parquet"}:
        gaslift_df = pl.read_parquet(file)
    else:
        raise ValueError(f"{file_extension=} not supported. Use 'parquet' or 'csv' instead.")

    if time_col not in gaslift_df.columns:
        raise ValueError(f"Missing time column '{time_col}' in gaslift data.")

    filtered_df = gaslift_df.filter(
        (pl.col(time_col) >= time_of_first_measurement)
        & (pl.col(time_col) < time_of_last_measurement)
    )

    result = {}
    for col in filtered_df.columns:
        if col in {time_col, "time"}:
            continue

        non_null_mask = filtered_df[col].is_not_null()
        if non_null_mask.any():
            result[col] = (
                filtered_df.filter(non_null_mask)[time_col],
                filtered_df.filter(non_null_mask)[col].to_list(),
            )

    return result


def load_raw_process_data_files(
    data_storage: DataStorage,
    mapping: FieldMapping,
    config: LoadRawProcessDataConfig,
    logger: logging.Logger,
) -> tuple[pl.DataFrame, list[DataFile]]:
    """
    Load the gaslift data from a files that were preprocessed by the gaslift pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        mapping (FieldMapping): FieldMapping object containing field mapping data.
        config (LoadRawProcessDataConfig): Configuration specifying file filter, extension, headers,
                                           time column index, and gaslift column indices.
        logger (logging.Logger): Logger for logging information.

    Returns:
        pl.DataFrame: A DataFrame containing the loaded and processed gaslift data.
    """

    process_data_files = collect_process_data_files(
        data_storage=data_storage,
        sub_directory="",
        start_time=config.start_time,
        stop_time=config.stop_time,
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        time_format=config.time_format,
        logger=logger,
    )

    df = load_raw_process_data_from_files(
        data_storage=data_storage,
        reference_files=process_data_files,
        header=config.header,
        mapping=mapping,
    )
    return df, process_data_files


def load_raw_process_data_from_files(
    data_storage: DataStorage,
    reference_files: list[DataFile],
    mapping: FieldMapping,
    header: list[int] = [0],
) -> pl.DataFrame:
    """
    Load raw gaslift data from tabular files (CSV, PARQUET or XLSX).
    If an Excel file has only one sheet, the group prefix is the file stem;
    otherwise, the sheet name is appended.
    Args:
        data_storage (DataStorage): The data storage for reference files.
        reference_files (list[DataFile]): The list of reference files.
        mapping (FieldMapping): FieldMapping object containing field mapping data.
        header (list[int]): List of row indices to use as headers.
    Returns:
        pl.DataFrame: A DataFrame containing the loaded and processed gaslift data.
    """

    process_data = pl.DataFrame()
    for reference_file in reference_files:
        process_data = pl.concat(
            [
                process_data,
                load_tabular_file(
                    data_storage=data_storage,
                    file_path=reference_file.filepath,
                    header=header,
                ),
            ],
            how="diagonal",  # Equivalent to pandas join='outer'
            rechunk=True,
        )

    # Drop columns that are entirely null
    null_cols = [col for col in process_data.columns if process_data[col].is_null().all()]
    process_data = process_data.drop(null_cols)

    # Extract only columns specified in mapping (values)
    columns_to_extract = mapping.columns
    available_columns = [col for col in columns_to_extract if col in process_data.columns]

    # Select only the available columns
    process_data = process_data.select(available_columns)

    return process_data


def save_gaslift_data(
    data_storage: DataStorage,
    gaslift_data_dict: dict[str, pl.DataFrame],
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    job_name: str | Path = "",
):
    """
    Store a DataFrame as a Parquet file in local or Azure Blob Storage.
    Output naming convention: "{well_name}_{time[optional]}.{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        gaslift_data_dict (dict[str, pl.DataFrame]): Dictionary of DataFrames to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger): Logger for logging information.
        job_name (str | Path): Job name or path prefix for saving files.
    """
    for data_name, data in gaslift_data_dict.items():
        if data.is_empty():
            logger.warning(f"Skipping empty DataFrame for key: {data_name}")
            continue

        time_range_tag = get_time_range_tag(data["time"])
        file_path = Path(
            *[
                job_name,
                Dirnames.cleaned_gaslift,
                f"{data_name}_{time_range_tag}.{file_extension}",
            ],
        )

        with data_storage.open_write_stream(file_path) as file:
            # Save DataFrame to the specified format
            ext = file_extension.lower().lstrip(".")
            if ext == "csv":
                data.write_csv(file)
            elif ext == "parquet":
                data.write_parquet(file)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")

        logger.info(f"Reference data saved to {file_path}")
