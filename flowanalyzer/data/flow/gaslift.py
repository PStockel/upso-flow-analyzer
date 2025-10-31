"""This module contains functions to load gaslift data (raw) from tabular reference files."""

import logging

from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_reference.dataclasses import (
    ReferenceDataGroup,
    ReferenceIndicesGroup,
)
from flowanalyzer.utils.tabularutils import load_and_split_tabular_file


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
