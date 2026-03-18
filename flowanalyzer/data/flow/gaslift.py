"""This module contains functions to load gaslift data (raw) from tabular reference files."""

import logging
from collections import defaultdict
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_reference.core.constants import UNIX_TIMESTAMP_COLUMN
from flowanalyzer.preprocess_reference.core.dataclasses import (
    ReferenceDataGroup,
    ReferenceIndicesGroup,
)
from flowanalyzer.utils.filenames import Dirnames
from flowanalyzer.utils.tabularutils import get_time_range_tag, load_and_split_tabular_file


def load_cleaned_gaslift_from_file(
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
    sub_directory: str | Path = "",
    logger: logging.Logger | None = None,
) -> dict[str, tuple[pd.Series, pd.Series]]:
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
        dict[str, tuple[pd.Series, pd.Series]]: Dictionary containing (timestamps, values)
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
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """
    Load and aggregate cleaned gaslift data from multiple files within the specified time range.
    Args:
        data_storage (DataStorage): The data storage for reference files.
        gaslift_files (list[DataFile]): The list of gaslift data files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
    Returns:
        dict[str, tuple[pd.Series, pd.Series]]: A dictionary where keys are attribute names
        and values are tuples of (timestamps, values) as pd.Series.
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
        df = pd.concat(
            [pd.DataFrame({UNIX_TIMESTAMP_COLUMN: t, "value": v}) for t, v in series_list],
            ignore_index=True,
        )
        df = df.sort_values(UNIX_TIMESTAMP_COLUMN)
        df = df.drop_duplicates(subset=UNIX_TIMESTAMP_COLUMN, keep="last")

        gaslift_data[attr] = (
            df[UNIX_TIMESTAMP_COLUMN].reset_index(drop=True),
            df["value"].reset_index(drop=True),
        )

    return gaslift_data


def read_gaslift_as_series(
    file: BinaryIO,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    time_col: str = UNIX_TIMESTAMP_COLUMN,
    file_extension: str = "csv",
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """
    Read single gaslift CSV or parquet file and return data as a dict of pd.Series
    within the specified time range.
    Args:
        file (BinaryIO): The CSV or parquet file object to read.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        time_col (str): The name of the time column in the CSV or parquet file.
        file_extension (str): The file extension indicating the file type ("csv" or "parquet").

    Returns:
        dict[str, tuple[pd.Series, pd.Series]]: A dictionary where keys are attribute names
        and values are tuples of (timestamps, values) as pd.Series.

    Raises:
        ValueError: If the file extension is not supported or if the time column is missing.
    """
    if file_extension in {"csv", ".csv"}:
        gaslift_df = pd.read_csv(file)
    elif file_extension in {"parquet", ".parquet"}:
        gaslift_df = pd.read_parquet(file)
    else:
        raise ValueError(f"{file_extension=} not supported. Use 'parquet' or 'csv' instead.")

    if time_col not in gaslift_df.columns:
        raise ValueError(f"Missing time column '{time_col}' in gaslift data.")

    filtered_df = gaslift_df[
        (gaslift_df[time_col] >= time_of_first_measurement)
        & (gaslift_df[time_col] < time_of_last_measurement)
    ]

    result = {}
    for col in filtered_df.columns:
        if col in {time_col, "time"}:
            continue

        non_nan_mask = filtered_df[col].notna()
        if non_nan_mask.any():
            result[col] = (
                filtered_df[time_col][non_nan_mask],
                filtered_df[col][non_nan_mask].tolist(),
            )

    return result


def load_raw_gaslift_files(
    reference_storage: DataStorage,
    config: LoadRawGasliftConfig,
    logger: logging.Logger,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw gaslift data from a file path or blob storage
    and parse the files to a pandas DataFrame dict.

    Args:
        reference_storage (DataStorage): The data storage for reference files.
        config (LoadRawGasliftConfig): The configuration for loading gaslift data.
        logger (logging.Logger): The logger for logging information.
    Returns:
        dict[str, ReferenceDataGroup]: A dictionary mapping gaslift group names
        to their corresponding ReferenceDataGroup.
    """

    reference_files = collect_files(
        data_storage=reference_storage,
        sub_directory="",
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=logger,
    )

    df_dict = load_raw_gaslift_data_from_files(
        data_storage=reference_storage,
        reference_files=reference_files,
        config=config,
    )
    return df_dict


def load_raw_gaslift_data_from_files(
    data_storage: DataStorage,
    reference_files: list[DataFile],
    config: LoadRawGasliftConfig,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw gaslift data from tabular files (CSV or XLSX).
    If an Excel file has only one sheet, the group prefix is the file stem;
    otherwise, the sheet name is appended.
    Args:
        data_storage (DataStorage): The data storage for reference files.
        reference_files (list[DataFile]): The list of reference files.
        config (LoadRawGasliftConfig): The configuration for loading gaslift data.
    Returns:
        dict[str, ReferenceDataGroup]: A dictionary mapping gaslift group names
        to their corresponding ReferenceDataGroup.
    """

    ref_data_dict: dict[str, ReferenceDataGroup] = {}

    for reference_file in reference_files:
        column_groups = _get_gaslift_column_conversion_dict(config)

        ref_data_dict.update(
            load_and_split_tabular_file(
                data_storage=data_storage,
                file_path=reference_file.filepath,
                header=config.header,
                column_groups=column_groups,
            )
        )
    return ref_data_dict


def _get_gaslift_column_conversion_dict(
    raw_ref_config: LoadRawGasliftConfig,
) -> dict[str, ReferenceIndicesGroup]:
    """
    Get column groups for loading gaslift data.
    Args:
        raw_ref_config (LoadRawGasliftConfig): The raw gaslift configuration.
    Returns:
        dict[str, ReferenceIndicesGroup]: A mapping of gaslift group names
        to their column indices.
    """

    column_groups = {}

    column_groups["gaslift"] = ReferenceIndicesGroup(
        column_indices=(raw_ref_config.time_column, *raw_ref_config.gaslift_columns),
        unit=None,
    )

    return column_groups


def save_gaslift_data(
    data_storage: DataStorage,
    gaslift_data_dict: dict[str, pd.DataFrame],
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    job_name: str | Path = "",
):
    """
    Store a DataFrame as a Parquet file in local or Azure Blob Storage.
    Output naming convention: "{well_name}_{time[optional]}.{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        gaslift_data_dict (dict[str, pd.DataFrame]): Dictionary of DataFrames to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger): Logger for logging information.
        job_name (str | Path): Job name or path prefix for saving files.
    """
    for data_name, data in gaslift_data_dict.items():
        if data.empty:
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
                data.to_csv(file, index=False)
            elif ext == "parquet":
                data.to_parquet(file, index=False)
            else:
                raise ValueError(f"Unsupported file extension: {file_extension}")

        logger.info(f"Reference data saved to {file_path}")
