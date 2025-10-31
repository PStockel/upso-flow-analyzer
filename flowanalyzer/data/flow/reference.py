"""This module contains functions to load reference data from files."""

import io
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import interpolate

from flowanalyzer.data.file import DataFile, collect_files
from flowanalyzer.data.flow.flowdata import FlowData
from flowanalyzer.datastorage.datastoragebase import DataStorage
from flowanalyzer.preprocess_gaslift.configs import LoadRawGasliftConfig
from flowanalyzer.preprocess_reference.configs import (
    LoadRawReferencesConfig,
)
from flowanalyzer.preprocess_reference.constants import PHASE_LIST
from flowanalyzer.preprocess_reference.dataclasses import (
    ReferenceDataGroup,
    ReferenceIndicesGroup,
)
from flowanalyzer.utils.filenames import Dirnames


def load_cleaned_reference_from_file(  # noqa: PLR0913
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
    sub_directory: str | Path = "",
    logger: Optional[logging.Logger] = None,
) -> dict[str, list[FlowData]]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.

    Returns:
        dict[str, list[FlowData]]: Dictionary containing list of FlowData objects for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """

    reference_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=file_extension,
        logger=logger,
    )

    separator_data = {}
    for phase in PHASE_LIST:
        phase_file_list = [file for file in reference_files if phase in file.filename]
        if phase_file_list:
            separator_data[phase] = get_separator_data_in_timerange(
                phase,
                data_storage=data_storage,
                reference_files=phase_file_list,
                start_time=time_of_first_measurement,
                stop_time=time_of_last_measurement,
            )

    return separator_data


def load_cleaned_reference_dataframe_from_file(  # noqa: PLR0913
    data_storage: DataStorage,
    file_pattern: str,
    time_of_first_measurement: float,
    time_of_last_measurement: float,
    file_extension: str = ".csv",
    sub_directory: str | Path = "",
    logger: Optional[logging.Logger] = None,
) -> dict[str, pd.DataFrame]:
    """
    Load the reference data from a files that were preprocessed by the reference pipeline.

    Args:
        data_storage (DataStorage): Data storage object to access the files.
        sub_directory (str): Subdirectory where the reference files are stored.
        file_pattern (str): Pattern to match the reference files.
        file_extension (str): File extension of the reference files.
        time_of_first_measurement (float): Start time for filtering the data (unix).
        time_of_last_measurement (float): End time for filtering the data (unix).
        logger (logging.Logger): Logger for logging information.

    Returns:
        dict[str, pd.DataFrame]: Dictionary containing DataFrames for each phase.
            The keys are the phase names (e.g., "water", "gas").
    """

    reference_files = collect_files(
        data_storage=data_storage,
        sub_directory=sub_directory,
        filter_str=file_pattern,
        file_extension=file_extension,
        logger=logger,
    )

    separator_data = {}
    for phase in PHASE_LIST:
        phase_file_list = [file for file in reference_files if phase in file.filename]
        if phase_file_list:
            filtered_df = pd.DataFrame()
            for reference_file in phase_file_list:
                with data_storage.get(reference_file.filepath) as file:
                    separator_data_df = pd.read_csv(file)

                    # Filter the DataFrame directly using boolean indexing for efficiency
                    filtered_df = pd.concat(
                        [
                            filtered_df,
                            separator_data_df[
                                (separator_data_df["unix_timestamp"] >= time_of_first_measurement)
                                & (separator_data_df["unix_timestamp"] < time_of_last_measurement)
                            ],
                        ],
                        ignore_index=True,
                    )

            separator_data[phase] = filtered_df

    return separator_data


def get_separator_data_in_timerange(
    phase: str,
    data_storage: DataStorage,
    reference_files: list[DataFile],
    start_time: float,
    stop_time: float,
) -> list[FlowData]:
    """
    Get the reference phase data in a specified time range.
    This function reads the reference files and extracts the flow data for the given phase
    within the specified time range.
    Args:
        phase (str): The phase name.
        data_storage (DataStorage): Data storage object to access the files.
        reference_files (List[DataFile]): List of reference files to read.
        start_time (float): Start time for filtering the data (unix).
        stop_time (float): End time for filtering the data (unix).

    Returns:
        list[FlowData]: List FlowData objects for given phase.
    """
    all_flow_data = []
    for reference_file in reference_files:
        with data_storage.get(reference_file.filepath) as file:
            separator_data_df = pd.read_csv(file)

            # Filter the DataFrame directly using boolean indexing for efficiency
            filtered_df = separator_data_df[
                (separator_data_df["unix_timestamp"] >= start_time)
                & (separator_data_df["unix_timestamp"] < stop_time)
            ]

            # Iterate through the filtered rows and create FlowData objects
            for _, row in filtered_df.iterrows():
                all_flow_data.append(
                    FlowData(
                        phase_name=phase,
                        timestamp=float(row["unix_timestamp"]),
                        flowrate=float(row["flowrate"]),
                        source_file=reference_file,
                    )
                )

    return all_flow_data


def load_raw_reference_files(
    reference_storage: DataStorage,
    config: LoadRawReferencesConfig,
    logger: logging.Logger,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw volume data from a file path or blob storage to a pandas DataFrame dict.
    """

    reference_files = collect_files(
        data_storage=reference_storage,
        sub_directory="",
        filter_str=config.filter_string,
        file_extension=config.file_extension,
        logger=logger,
    )

    df_dict = load_raw_reference_data_from_files(
        data_storage=reference_storage,
        reference_files=reference_files,
        config=config,
    )
    return df_dict


def load_raw_reference_data_from_files(
    data_storage: DataStorage,
    reference_files: list[DataFile],
    config: LoadRawReferencesConfig,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw reference data from tabular files (CSV or XLSX), optionally
    splitting them into logical groups.
    If an Excel file has only one sheet, the group prefix is the file stem;
    otherwise, the sheet name is appended.
    """

    ref_data_dict: dict[str, ReferenceDataGroup] = {}

    for reference_file in reference_files:
        column_groups = _get_volume_column_conversion_dict(config)
        extract_misc = False

        ref_data_dict.update(
            _load_and_split_tabular_file(
                data_storage=data_storage,
                file_path=reference_file.filepath,
                header=config.header,
                column_groups=column_groups,
                extract_misc=extract_misc,
            )
        )
    return ref_data_dict


def load_raw_gaslift_files(
    reference_storage: DataStorage,
    config: LoadRawGasliftConfig,
    logger: logging.Logger,
) -> dict[str, ReferenceDataGroup]:
    """
    Load raw gaslift data from a file path or blob storage to a pandas DataFrame dict.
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
    """

    ref_data_dict: dict[str, ReferenceDataGroup] = {}

    for reference_file in reference_files:
        column_groups = _get_gaslift_column_conversion_dict(config)
        extract_misc = True

        ref_data_dict.update(
            _load_and_split_tabular_file(
                data_storage=data_storage,
                file_path=reference_file.filepath,
                header=config.header,
                column_groups=column_groups,
                extract_misc=extract_misc,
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


def _get_volume_column_conversion_dict(
    raw_ref_config: LoadRawReferencesConfig,
) -> dict[str, ReferenceIndicesGroup]:
    """
    Get column groups and unit conversions for loading reference data.
    Args:
        raw_ref_config (LoadRawReferencesConfig): The raw reference configuration.
    Returns:
        dict[str, ReferenceIndicesGroup]: A mapping of reference group names
        to their column indices and units.
    """

    column_groups: dict[str, ReferenceIndicesGroup] = {}

    specs = {
        "water": (
            raw_ref_config.water_unit.lower(),
            raw_ref_config.water_time_column,
            raw_ref_config.water_data_column,
        ),
        "oil": (
            raw_ref_config.oil_unit.lower(),
            raw_ref_config.oil_time_column,
            raw_ref_config.oil_data_column,
        ),
        "gas": (
            raw_ref_config.gas_unit.lower(),
            raw_ref_config.gas_time_column,
            raw_ref_config.gas_data_column,
        ),
    }

    for group_name, (unit_raw, t_col, d_col) in specs.items():
        unit = (unit_raw or "").lower()

        column_groups[group_name] = ReferenceIndicesGroup(
            column_indices=(t_col, d_col),
            unit=unit,
        )

    return column_groups


def _load_and_split_tabular_file(
    data_storage: DataStorage,
    file_path: Path,
    header: list[int],
    column_groups: dict[str, ReferenceIndicesGroup],
    extract_misc: bool,
) -> dict[str, ReferenceDataGroup]:
    dataframes = _load_tabular_file_to_dataframes(
        data_storage=data_storage,
        filepath=file_path,
        header=header,
    )

    split_dict = {}
    for name, df in dataframes.items():
        split_dict.update(
            _split_dataframe_by_column_group(
                df=df,
                group_prefix=name,
                column_groups=column_groups,
                extract_misc=extract_misc,
            ),
        )
    return split_dict


def _load_tabular_file_to_dataframes(
    data_storage: DataStorage,
    filepath: Path,
    header: list[int] | None,
) -> dict[str, pd.DataFrame]:
    """
    Read a CSV or XLSX file from data_storage and return a dict of DataFrames.

    Args:
        data_storage: Storage handler providing a `.get(path)` context manager.
        filepath: Full path to the file containing suffix. e.g. "path_to_file/reference.csv"
        header: Header row(s) for pandas read operations.

    Returns:
        Dict mapping names to pandas DataFrames.
    """
    suffix = filepath.suffix.lower()
    group_prefix = filepath.stem.lower()
    dataframes: dict[str, pd.DataFrame] = {}

    with data_storage.get(filepath) as file:
        if suffix == ".xlsx":
            excel = pd.ExcelFile(file, engine="openpyxl")
            sheet_names = excel.sheet_names

            if not sheet_names:
                raise ValueError(f"No sheets found in {filepath}")

            # If only one sheet → use file stem as key
            if len(sheet_names) == 1:
                sheet_name = sheet_names[0]
                df = _parse_single_sheet(file, sheet_name, header)
                dataframes[group_prefix] = df
            else:
                for sheet_name in sheet_names:
                    df = _parse_single_sheet(file, sheet_name, header)
                    dataframes[f"{group_prefix}_{sheet_name.lower()}"] = df

        elif suffix == ".csv":
            df = pd.read_csv(file, header=header)
            dataframes[group_prefix] = df

        else:
            raise ValueError(f"Unsupported file type: {filepath}")

    return dataframes


def _parse_single_sheet(
    bio: io.BytesIO,
    sheet_name: str,
    header: list[int],
) -> pd.DataFrame:
    """
    Reads a specific sheet from an Excel file with header detection if header is not provided.
    """
    # Reset the buffer to the beginning for each read
    bio.seek(0)

    if header is not None:
        df = pd.read_excel(bio, sheet_name=sheet_name, header=header, engine="openpyxl")
    else:
        raw_df = pd.read_excel(bio, sheet_name=sheet_name, header=None, engine="openpyxl")
        detected = _auto_detect_header_rows(raw_df)

        if detected:
            bio.seek(0)
            df = pd.read_excel(bio, sheet_name=sheet_name, header=detected, engine="openpyxl")
        else:
            df = raw_df

    # Flatten MultiIndex if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [": ".join([str(c) for c in col if pd.notna(c)]) for col in df.columns.values]

    return df


def _auto_detect_header_rows(
    df: pd.DataFrame,
    max_rows_to_check=5,
    str_like_threshold: float = 0.7,
    num_like_threshold: float = 0.3,
) -> list[int]:
    """
    Detect likely header rows in a raw DataFrame by inspecting first N rows.
    Returns the row indices (0-based) that likely make up the header.

    NOTE: This is a preliminary approach and needs to be improved for better accuracy.
    Suggest to use header parameter if known.
    """
    header_rows = []

    for i in range(min(max_rows_to_check, len(df))):
        row = df.iloc[i]

        # Check 1: % of string-like cells
        str_like_ratio = row.apply(lambda x: isinstance(x, str) or pd.isna(x)).mean()

        # Check 2: % of numeric-like cells
        num_like_ratio = row.apply(lambda x: isinstance(x, (int, float)) and not pd.isna(x)).mean()

        if str_like_ratio > str_like_threshold and num_like_ratio < num_like_threshold:
            header_rows.append(i)
        else:
            break  # stop at first data-like row

    return header_rows


def _split_dataframe_by_column_group(
    df: pd.DataFrame,
    group_prefix: str,
    column_groups: dict[str, ReferenceIndicesGroup],
    extract_misc: bool,
) -> dict[str, ReferenceDataGroup]:
    """
    Split a DataFrame into multiple DataFrames based on specified column groups.
    Args:
        df (pd.DataFrame): The input DataFrame to split.
        group_prefix (str): The prefix to use for naming the output groups.
        column_groups (dict[str, ReferenceIndicesGroup]): The column groups to use for splitting.
        extract_misc (bool): Whether to extract miscellaneous columns.
    Returns:
        dict[str, ReferenceDataGroup]: A mapping of group names to their corresponding DataFrames.
    """
    data_per_group = {}

    if column_groups:
        for group_name, group_vals in column_groups.items():
            valid_indices = [i for i in group_vals.column_indices if i < len(df.columns)]

            if not valid_indices:
                continue

            df_group = df.iloc[:, valid_indices].copy()

            if extract_misc:
                df_clean = df_group.dropna(how="all", subset=df_group.columns[1:])
            else:
                df_clean = df_group.dropna()

            data_per_group[f"{group_prefix}_{group_name}"] = ReferenceDataGroup(
                data=df_clean,
                unit=group_vals.unit,
            )
    else:
        data_per_group[group_prefix] = ReferenceDataGroup(
            data=df,
        )

    return data_per_group


def get_time_range_tag(time_col: pd.Series) -> str:
    """
    Get the time range of a DataFrame from its time column.
    """
    time_col = pd.to_datetime(time_col, errors="coerce").dropna()

    if not time_col.empty:
        first_ts = time_col.iloc[0]
        last_ts = time_col.iloc[-1]

        first_str = first_ts.strftime("%Y-%m-%dT%H%M")
        last_str = last_ts.strftime("%Y-%m-%dT%H%M")

        time_range_tag = f"{first_str}-{last_str}"
    else:
        time_range_tag = "no_valid_timestamps"
    return time_range_tag


def save_reference_data(
    data_storage: DataStorage,
    reference_data_dict: dict[str, pd.DataFrame],
    file_extension: str = ".csv",
    logger: logging.Logger | None = None,
    job_name: str | Path = "",
):
    """
    Store a DataFrame as a Parquet file in local or Azure Blob Storage.
    Output naming convention: "{well_name}_{time[optional]}.{file_extension}"

    Args:
        data_storage (DataStorage): Data storage object to save the files.
        reference_data_dict (dict[str, pd.DataFrame]): Dictionary of DataFrames to save.
        file_extension (str): File extension for the output files (e.g., ".csv", ".parquet").
        logger (logging.Logger): Logger for logging information.
        job_name (str | Path): Job name or path prefix for saving files.
    """
    for data_name, data in reference_data_dict.items():
        if data.empty:
            logger.warning(f"Skipping empty DataFrame for key: {data_name}")
            continue

        time_range_tag = get_time_range_tag(data["time"])

        file_path = Path(
            *[
                job_name,
                Dirnames.cleaned_reference,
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


def interpolate_reference_data(
    reference_flowdata: dict[str, list[FlowData]],
    separator_sampling_time: float,
) -> dict[str, list[FlowData]]:
    """
    Interpolate the reference data to a common time base.

    Args:
        reference_flowdata (dict[str, list[FlowData]]): Dictionary of FlowData objects indexed by
                        their keys.
        separator_sampling_time (float): The time interval for interpolation in seconds.

    Returns:
        dict[str, list[FlowData]]: Dictionary of FlowData objects with interpolated timestamps and
            flowrates indexed with phase.
    """

    min_time = -1
    max_time = np.inf
    # get max and min time over all phases (max time range)
    for phase, flowdata_list in reference_flowdata.items():
        timestamps = [flowdata.timestamp for flowdata in flowdata_list]
        try:
            min_time = max(min_time, np.min(timestamps))
            max_time = min(max_time, np.max(timestamps))
        except ValueError:
            raise ValueError(
                f"No valid timestamps found for phase: {phase}."
                f"Make sure that reference data of all phases and embedding data "
                f"overlap in time."
            )
    common_reference_time = np.arange(min_time, max_time, separator_sampling_time)

    # remove sections from common_reference_time that are not covered by all references
    delete_list = []
    for timestamp in common_reference_time:
        check_valid = True
        for flowdata_list in reference_flowdata.values():
            flowdata_timestamps = [flowdata.timestamp for flowdata in flowdata_list]
            check_valid = check_valid and np.any(
                abs(flowdata_timestamps - timestamp) < 1.5 * separator_sampling_time,
            )
        if not check_valid:
            delete_list.append(timestamp)
    for timestamp in delete_list:
        common_reference_time = np.delete(
            common_reference_time,
            np.where(common_reference_time == timestamp),
        )

    # interpolate reference data to common time base
    for phase, flowdata_list in reference_flowdata.items():
        reference_time = [flowdata.timestamp for flowdata in flowdata_list]
        reference_array = np.array([flowdata.flowrate for flowdata in flowdata_list])

        f = interpolate.interp1d(
            np.squeeze(reference_time),
            np.squeeze(reference_array),
            fill_value="extrapolate",
        )

        reference_array = f(common_reference_time)

        reference_flowdata[phase] = [
            FlowData(
                phase_name=phase,
                timestamp=common_reference_time[idx],
                flowrate=reference_array[idx],
            )
            for idx in range(len(common_reference_time))
        ]

    return reference_flowdata
